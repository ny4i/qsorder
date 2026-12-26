//! The UDP socket that the logger's packets arrive on.

use socket2::{Domain, Protocol, Socket, Type};
use std::{
    fmt, io,
    net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket},
};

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
    /// Without a group the port is claimed for this program alone: if two shared it, each packet sent
    /// to this computer would reach only one of them, and neither could tell. In a group each program
    /// gets a copy of its own, so there the port is shared.
    pub fn open(&self) -> io::Result<UdpSocket> {
        let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        if self.group.is_some() {
            sock.set_reuse_address(true)?;
            #[cfg(target_os = "macos")]
            sock.set_reuse_port(true)?;
        } else {
            // Elsewhere a plain bind is exclusive.
            #[cfg(windows)]
            sock.set_exclusive_address(true)?;
        }
        sock.bind(&SocketAddr::from((Ipv4Addr::UNSPECIFIED, self.port)).into())?;
        let sock = sock.into();
        self.join(&sock)?;
        Ok(sock)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const GROUP: Option<Ipv4Addr> = Some(Ipv4Addr::new(239, 255, 12, 60));

    fn free_port() -> u16 {
        UdpSocket::bind("0.0.0.0:0").unwrap().local_addr().unwrap().port()
    }

    #[test]
    fn a_port_without_a_group_is_for_one_program() {
        let own = Address { port: free_port(), group: None };
        let held = own.open().unwrap();
        assert!(!own.free());
        assert!(!Address { group: GROUP, ..own }.free(), "nor can it be shared from the other side");
        // As programs do that share ports.
        let other = Socket::new(Domain::IPV4, Type::DGRAM, None).unwrap();
        other.set_reuse_address(true).unwrap();
        assert!(other.bind(&SocketAddr::from((Ipv4Addr::LOCALHOST, own.port)).into()).is_err());
        drop(held);
        assert!(own.free());
    }

    #[test]
    fn every_program_in_a_group_hears_each_packet_once() {
        let at = Address { port: free_port(), group: GROUP };
        let listeners = [at.open().unwrap(), at.open().unwrap()];
        at.join(&listeners[0]).ok(); // again, as `Engine::listen` does
        for i in if_addrs::get_if_addrs().unwrap() {
            let IpAddr::V4(ip) = i.ip() else { continue };
            let tx = Socket::new(Domain::IPV4, Type::DGRAM, None).unwrap();
            tx.set_multicast_if_v4(&ip).unwrap();
            let sent = tx.send_to(b"QSO", &SocketAddr::from((GROUP.unwrap(), at.port)).into());
            if sent.is_err() && !ip.is_loopback() {
                continue; // a network that takes no multicast, or is not connected
            }
            for sock in &listeners {
                let mut buf = [0; 10];
                sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                assert_eq!(sock.recv(&mut buf).expect(&i.name), 3);
                sock.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
                assert!(sock.recv(&mut buf).is_err(), "a second copy on {}", i.name);
            }
        }
    }
}
