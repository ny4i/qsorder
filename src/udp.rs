//! The logger's UDP port. Other programs may listen on it too, but only one qsorder.

use socket2::{Domain, Protocol, Socket, Type};
use std::{
    fmt,
    fs::{File, TryLockError},
    io,
    net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket},
};

/// The open port.
pub struct Port {
    pub sock: UdpSocket,
    /// Held as long as the port is open. `None` if the lock file cannot be used.
    _lock: Option<File>,
}

/// Where the logger sends to: a port of this computer, or with `group` a multicast group, which any
/// number of programs can listen to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address {
    pub port: u16,
    pub group: Option<Ipv4Addr>,
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "UDP port {}", self.port)?;
        self.group.map_or(Ok(()), |g| write!(f, ", multicast group {g}"))
    }
}

impl Address {
    /// Opens the port so that other programs can open it too, if they also ask for that. All of them get
    /// what is sent to a broadcast address or to the group, but only one gets what is sent to 127.0.0.1.
    pub fn open(&self) -> io::Result<Port> {
        let lock = lock(self.port)?;
        let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        sock.set_reuse_address(true)?;
        #[cfg(target_os = "macos")] // there SO_REUSEADDR alone does not share a port
        sock.set_reuse_port(true)?;
        sock.set_broadcast(true)?;
        sock.bind(&SocketAddr::from((Ipv4Addr::UNSPECIFIED, self.port)).into())?;
        let sock = sock.into();
        self.join(&sock)?;
        Ok(Port { sock, _lock: lock })
    }

    /// Joins the group, if there is one, on every network of this computer: the system's default for
    /// multicast may be a VPN or a virtual network, not the one the logger is on. Loopback keeps a logger
    /// on this computer heard without any. One of them is enough. Joining again does no harm: an error
    /// then means that nothing changed.
    pub fn join(&self, sock: &UdpSocket) -> io::Result<()> {
        let Some(group) = self.group else { return Ok(()) };
        let networks = if_addrs::get_if_addrs().unwrap_or_else(|e| {
            log::warn!("the networks of this computer are not known: {e}");
            vec![]
        });
        let networks = networks.iter().filter_map(|i| match i.ip() {
            IpAddr::V4(ip) => Some(ip),
            IpAddr::V6(_) => None,
        });
        let mut result = sock.join_multicast_v4(&group, &Ipv4Addr::LOCALHOST);
        for ip in networks.filter(|ip| !ip.is_loopback()) {
            result = result.or(sock.join_multicast_v4(&group, &ip));
        }
        result
    }

    /// Whether this program could listen there now.
    pub fn free(&self) -> bool {
        self.open().is_ok()
    }
}

/// Fails if another qsorder has `port`: opening a shared port does not tell. The system lets go of
/// the lock when the program ends, however it ends.
/// Not opened to append: Windows does not lock such a file.
fn lock(port: u16) -> io::Result<Option<File>> {
    let file = std::env::temp_dir().join(format!("qsorder-udp-{port}.lock"));
    let locked =
        File::options().read(true).write(true).create(true).truncate(false).open(&file).map(|f| (f.try_lock(), f));
    match locked {
        Ok((Ok(()), f)) => Ok(Some(f)),
        Ok((Err(TryLockError::WouldBlock), _)) => Err(io::ErrorKind::AddrInUse.into()),
        Ok((Err(TryLockError::Error(e)), _)) | Err(e) => {
            log::warn!("{}: {e}", file.display());
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const GROUP: Option<Ipv4Addr> = Some(Ipv4Addr::new(239, 255, 12, 60));

    fn open(port: u16) -> io::Result<Port> {
        Address { port, group: None }.open()
    }

    /// Another program that shares the port.
    fn other(port: u16) -> io::Result<UdpSocket> {
        let sock = Socket::new(Domain::IPV4, Type::DGRAM, None)?;
        sock.set_reuse_address(true)?;
        #[cfg(target_os = "macos")]
        sock.set_reuse_port(true)?;
        sock.bind(&SocketAddr::from((Ipv4Addr::UNSPECIFIED, port)).into())?;
        Ok(sock.into())
    }

    fn unused() -> u16 {
        UdpSocket::bind("0.0.0.0:0").unwrap().local_addr().unwrap().port()
    }

    #[test]
    fn shares_the_port_whoever_comes_first() {
        let port = unused();
        let first = other(port).unwrap();
        let ours = open(port).unwrap();
        drop(first);
        let second = other(port).unwrap();
        drop((ours, second));
    }

    #[test]
    fn only_one_qsorder_has_the_port() {
        let port = unused();
        let ours = open(port).unwrap();
        assert_eq!(open(port).err().map(|e| e.kind()), Some(io::ErrorKind::AddrInUse));
        drop(ours);
        open(port).unwrap();
    }

    #[test]
    fn a_program_that_does_not_share_keeps_the_port() {
        let theirs = UdpSocket::bind("0.0.0.0:0").unwrap();
        assert!(open(theirs.local_addr().unwrap().port()).is_err());
    }

    /// Broadcasts within this computer, which not every system passes on.
    #[cfg(target_os = "linux")]
    #[test]
    fn all_programs_get_a_broadcast() {
        let port = unused();
        let (ours, other) = (open(port).unwrap(), other(port).unwrap());
        let tx = UdpSocket::bind("127.0.0.1:0").unwrap();
        tx.set_broadcast(true).unwrap();
        tx.send_to(b"qso", ("127.255.255.255", port)).unwrap();
        for sock in [&ours.sock, &other] {
            sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut buf = [0; 9];
            let n = sock.recv(&mut buf).unwrap();
            assert_eq!(&buf[..n], b"qso");
        }
    }

    #[test]
    fn every_program_in_a_group_hears_each_packet_once() {
        let at = Address { port: unused(), group: GROUP };
        let (ours, other) = (at.open().unwrap(), other(at.port).unwrap());
        at.join(&other).unwrap();
        at.join(&ours.sock).ok(); // again, as `Engine::listen` does
        for i in if_addrs::get_if_addrs().unwrap() {
            let IpAddr::V4(ip) = i.ip() else { continue };
            let tx = Socket::new(Domain::IPV4, Type::DGRAM, None).unwrap();
            tx.set_multicast_if_v4(&ip).unwrap();
            let sent = tx.send_to(b"QSO", &SocketAddr::from((GROUP.unwrap(), at.port)).into());
            if sent.is_err() && !ip.is_loopback() {
                continue; // a network that takes no multicast, or is not connected
            }
            for sock in [&ours.sock, &other] {
                let mut buf = [0; 10];
                sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                assert_eq!(sock.recv(&mut buf).expect(&i.name), 3);
                sock.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
                assert!(sock.recv(&mut buf).is_err(), "a second copy on {}", i.name);
            }
        }
    }
}
