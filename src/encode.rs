//! Streaming MP3 writer.

use crate::{files, ring::Frame};
use anyhow::{Context, Result, anyhow};
use mp3lame_encoder::{Bitrate, Builder, DualPcm, Encoder, FlushNoGap, Mode, MonoPcm};
use std::{
    fs::File,
    io::{Read, Write},
    num::NonZeroU32,
    path::Path,
};

/// Which input channels go into the file. SO2R uses one channel per radio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Channels {
    Stereo,
    Left,
    Right,
}

impl Channels {
    /// The samples of `frame` that go into the file.
    pub fn of(self, frame: &Frame) -> &[i16] {
        match self {
            Channels::Stereo => frame,
            Channels::Left => &frame[..1],
            Channels::Right => &frame[1..],
        }
    }
}

/// Fields of the ID3v2.4 tag at the start of a file. Those that are empty are left out.
#[derive(Clone, Debug, Default)]
pub struct Tags {
    pub title: String,
    /// The station worked.
    pub artist: String,
    /// My call.
    pub album_artist: String,
    /// The contest.
    pub album: String,
    /// `CQ` or `S&P`.
    pub genre: String,
    /// The radio's number.
    pub disc: String,
    /// The operator's call.
    pub composer: String,
    /// `2026-12-26T16:48:32`, which in a tag is UTC.
    pub date: String,
    /// Band and mode: `20m-USB`.
    pub grouping: String,
    /// About the contact, for people to read: goes into the comment.
    pub about: String,
    /// The logger's id of the contact: goes into the comment, where `id_of` finds it.
    pub id: String,
}

impl Tags {
    fn comment(&self) -> String {
        let mut comment = if self.about.is_empty() { OURS.into() } else { format!("{}, {OURS}", clean(&self.about)) };
        if !self.id.is_empty() && self.id.len() <= MAX_ID && self.id.chars().all(|c| c.is_ascii_graphic()) {
            comment += &format!("{ID}{}", self.id);
        }
        comment
    }

    fn bytes(&self) -> Vec<u8> {
        let mut frames = vec![];
        let mut add = |name: &[u8; 4], encoding: u8, text: String| {
            frames.extend(name);
            frames.extend(sync_safe(text.len() + 1));
            frames.extend([0, 0, encoding]); // no flags
            frames.extend(text.as_bytes());
        };
        // Windows takes a slash in these two for the end of a name: W1AW/3PA would be two artists.
        let whole = |call: &str| call.replace('/', "-");
        for (name, text) in [
            (b"TIT2", &self.title),
            (b"TPE1", &whole(&self.artist)),
            (b"TPE2", &self.album_artist),
            (b"TALB", &self.album),
            (b"TCON", &self.genre),
            (b"TPOS", &self.disc),
            (b"TCOM", &whole(&self.composer)),
            (b"TDRC", &self.date),
            (b"GRP1", &self.grouping),
        ] {
            if !text.is_empty() {
                add(name, 3, clean(text)); // UTF-8
            }
        }
        // Language, no description, and the text. It ends with a zero, where `id_of` stops. As ASCII:
        // Windows does not show a comment in UTF-8.
        let ascii = |c: char| if c.is_ascii() { c } else { '?' };
        add(b"COMM", 0, format!("eng\0{}\0", self.comment().chars().map(ascii).collect::<String>()));
        let mut tag = b"ID3\x04\0\0".to_vec();
        tag.extend(sync_safe(frames.len()));
        tag.extend(frames);
        tag
    }
}

/// Whoever sent the packet chose the text.
fn clean(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).take(MAX_TEXT).collect()
}

/// A length in a tag: 7 bits in each byte. `tag_len` reads it.
fn sync_safe(n: usize) -> [u8; 4] {
    [21, 14, 7, 0].map(|shift| (n >> shift) as u8 & 0x7F)
}

/// Artist of recordings that are not of a logged contact.
pub const DEFAULT_ARTIST: &str = "QSO Audio";

/// In the comment of each recording that we make.
const OURS: &str = "Qsorder by K3IT";
/// Follows it, before the id of the contact.
const ID: &str = ", ID ";
const MAX_ID: usize = 64;
const MAX_TEXT: usize = 500;
/// Our tags are much shorter. Those of other files may hold pictures.
const MAX_TAG: u64 = 65_536;

pub struct Mp3 {
    enc: Encoder,
    file: File,
    ch: Channels,
    buf: Vec<u8>,
}

fn encoder(rate: u32, out_rate: u32, ch: Channels) -> Result<Encoder> {
    let err = |e| anyhow!("mp3 encoder: {e:?}");
    let mut b = Builder::new().ok_or_else(|| anyhow!("mp3 encoder unavailable"))?;
    b.set_sample_rate(rate).map_err(err)?;
    b.set_num_channels(if ch == Channels::Stereo { 2 } else { 1 }).map_err(err)?;
    b.set_mode(if ch == Channels::Stereo { Mode::JointStereo } else { Mode::Mono }).map_err(err)?;
    b.set_output_sample_rate(NonZeroU32::new(out_rate)).map_err(err)?;
    b.set_brate(Bitrate::Kbps32).map_err(err)?;
    b.set_to_write_vbr_tag(false).map_err(err)?; // CBR, playable even if never finished
    b.build().map_err(err)
}

impl Mp3 {
    /// `rate` is the input rate; LAME resamples to `out_rate` (11025 Hz keeps 2.x file sizes).
    pub fn create(path: &Path, rate: u32, out_rate: u32, ch: Channels, tags: &Tags) -> Result<Self> {
        let enc = encoder(rate, out_rate, ch)?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = File::create(path)?;
        file.write_all(&tags.bytes())?;
        Ok(Self { enc, file, ch, buf: Vec::new() })
    }

    pub fn write(&mut self, frames: &[Frame]) -> Result<()> {
        self.buf.clear();
        self.buf.reserve(mp3lame_encoder::max_required_buffer_size(frames.len()));
        let pick = |i: usize| frames.iter().map(|f| f[i]).collect::<Vec<_>>();
        let res = match self.ch {
            Channels::Stereo => {
                let (l, r) = (pick(0), pick(1));
                self.enc.encode_to_vec(DualPcm { left: &l, right: &r }, &mut self.buf)
            }
            Channels::Left => self.enc.encode_to_vec(MonoPcm(&pick(0)), &mut self.buf),
            Channels::Right => self.enc.encode_to_vec(MonoPcm(&pick(1)), &mut self.buf),
        };
        res.map_err(|e| anyhow!("mp3 encode: {e:?}"))?;
        Ok(self.file.write_all(&self.buf)?)
    }

    pub fn finish(mut self) -> Result<()> {
        self.buf.clear();
        self.buf.reserve(7200);
        self.enc.flush_to_vec::<FlushNoGap>(&mut self.buf).map_err(|e| anyhow!("mp3 flush: {e:?}"))?;
        self.file.write_all(&self.buf)?;
        Ok(self.file.sync_all()?)
    }
}

/// Writes a complete clip in one go. It gets its name once it is on the disk, so neither a full
/// disk nor a crash leaves half a recording that looks like a whole one.
pub fn write_clip(path: &Path, rate: u32, out_rate: u32, ch: Channels, frames: &[Frame], tags: &Tags) -> Result<()> {
    let part = path.with_extension("mp3.part");
    let written = Mp3::create(&part, rate, out_rate, ch, tags).and_then(|mut mp3| {
        frames.chunks(rate as usize).try_for_each(|chunk| mp3.write(chunk))?;
        mp3.finish()
    });
    if written.is_err() {
        std::fs::remove_file(&part).ok();
        return written;
    }
    files::rename(&part, path).with_context(|| format!("the recording is in {}", part.display()))
}

/// The length of the ID3v2 tag that a file starts with; 0 without one.
fn tag_len(file: &[u8]) -> usize {
    match file {
        [b'I', b'D', b'3', _, _, _, a, b, c, d, ..] => {
            10 + [a, b, c, d].into_iter().fold(0, |n, b| n << 7 | (b & 0x7F) as usize)
        }
        _ => 0,
    }
}

/// The id of the contact in a recording of ours; `None` without one.
pub fn id_of(path: &Path) -> Option<String> {
    let mut head = vec![];
    File::open(path).ok()?.take(MAX_TAG).read_to_end(&mut head).ok()?;
    let tag = &head[..tag_len(&head).min(head.len())];
    let mark = format!("{OURS}{ID}");
    let at = tag.windows(mark.len()).position(|w| w == mark.as_bytes())? + mark.len();
    let id = tag[at..].iter().take_while(|b| b.is_ascii_graphic()).map(|b| *b as char).collect();
    Some(id)
}

/// Copies a recording of ours to `to`, with other tags around the same audio. False: `from` was not
/// made by qsorder, or has no tags.
fn copy_with_tags(from: &Path, to: &Path, tags: &Tags) -> Result<bool> {
    let old = std::fs::read(from)?;
    let Some(audio) = old.get(tag_len(&old)..) else { return Ok(false) };
    if !old[..old.len() - audio.len()].windows(OURS.len()).any(|w| w == OURS.as_bytes()) {
        return Ok(false);
    }
    let mut new = tags.bytes();
    new.extend(audio);
    let part = to.with_extension("mp3.part");
    let write = || {
        let mut f = File::create(&part)?;
        f.write_all(&new)?;
        // It stays where it was in a list by date.
        f.set_modified(std::fs::metadata(from)?.modified()?)?;
        f.sync_all()
    };
    if let Err(e) = write().and_then(|()| files::rename(&part, to)) {
        std::fs::remove_file(&part).ok();
        return Err(e.into());
    }
    Ok(true)
}

/// Gives a recording another name, and the tags that go with it. One without tags of ours only gets
/// the name.
pub fn rename_clip(from: &Path, to: &Path, tags: &Tags) -> Result<()> {
    if let Some(dir) = to.parent() {
        std::fs::create_dir_all(dir)?;
    }
    match copy_with_tags(from, to, tags) {
        Ok(true) => {
            if let Err(e) = files::remove(from) {
                std::fs::remove_file(to).ok(); // one name for one recording
                return Err(e.into());
            }
            return Ok(());
        }
        Ok(false) => {}
        Err(e) => log::warn!("{}: no new tags: {e:#}", from.display()),
    }
    Ok(files::rename(from, to)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One second of a 600 Hz tone on the left channel, silence on the right.
    fn tone(rate: u32) -> Vec<Frame> {
        (0..rate)
            .map(|i| [((i as f32 * 600.0 * std::f32::consts::TAU / rate as f32).sin() * 8000.0) as i16, 0])
            .collect()
    }

    #[test]
    fn writes_valid_mp3() {
        let dir = std::env::temp_dir().join(format!("qsorder-enc-{}", std::process::id()));
        for ch in [Channels::Stereo, Channels::Left, Channels::Right] {
            let path = dir.join(format!("{ch:?}.mp3"));
            write_clip(&path, 48000, 11025, ch, &tone(48000), &Tags::default()).unwrap();
            let data = std::fs::read(&path).unwrap();
            assert!(data.starts_with(b"ID3") && data[tag_len(&data)] == 0xFF, "{ch:?}: a tag, then a frame");
            // 1 s at 32 kbps is ~4 kB of audio frames on top of the tag.
            assert!(data.len() > 3000, "{ch:?}: only {} bytes", data.len());
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3, "nothing else is left");
        std::fs::remove_dir_all(dir).ok();
    }

    /// The frames of a tag: name and text.
    fn frames(file: &[u8]) -> Vec<(String, String)> {
        let (mut rest, mut all) = (&file[10..tag_len(file)], vec![]);
        while let [a, b, c, d, w, x, y, z, 0, 0, encoding, ..] = *rest {
            assert_eq!(encoding, if rest.starts_with(b"COMM") { 0 } else { 3 });
            let end = 10 + [w, x, y, z].into_iter().fold(0, |n, b| n << 7 | b as usize);
            let text = String::from_utf8(rest[11..end].to_vec()).unwrap();
            all.push((String::from_utf8(vec![a, b, c, d]).unwrap(), text));
            rest = &rest[end..];
        }
        assert!(rest.is_empty());
        all
    }

    #[test]
    fn tags_hold_the_contact() {
        let tags = Tags {
            title: "W8DF_de_NY4I".into(),
            artist: "W1AW/3PA".into(),
            album_artist: "NY4I/4".into(),
            composer: "NY4I/4".into(),
            album: "Caf\u{e9}\n".into(),
            genre: "S&P".into(),
            date: "2026-12-26T16:48:32".into(),
            about: "\u{e9}".repeat(1000),
            id: "a1".into(),
            ..Tags::default()
        };
        let comment = format!("eng\0{}, Qsorder by K3IT, ID a1\0", "?".repeat(MAX_TEXT));
        let want = [
            ("TIT2", "W8DF_de_NY4I"),
            ("TPE1", "W1AW-3PA"),
            ("TPE2", "NY4I/4"),
            ("TALB", "Caf\u{e9}"),
            ("TCON", "S&P"),
            ("TCOM", "NY4I-4"),
            ("TDRC", "2026-12-26T16:48:32"),
            ("COMM", &comment),
        ];
        assert_eq!(frames(&tags.bytes()), want.map(|(n, t)| (n.to_owned(), t.to_owned())));
        assert_eq!(Tags { id: "two words".into(), ..Tags::default() }.comment(), "Qsorder by K3IT");
    }

    #[test]
    fn a_renamed_clip_keeps_its_audio_and_gets_new_tags() {
        let dir = std::env::temp_dir().join(format!("qsorder-enc-rename-{}", std::process::id()));
        let (from, to) = (dir.join("a").join("W1AW.mp3"), dir.join("b").join("W1AX_de_K3IT.mp3"));
        let tags = |title: &str| Tags {
            title: title.into(),
            album: "CQWWCW".into(),
            id: "0123456789abcdef0123456789abcdef".into(),
            ..Tags::default()
        };
        write_clip(&from, 8000, 11025, Channels::Stereo, &tone(8000), &tags("W1AW")).unwrap();
        let old = std::fs::read(&from).unwrap();
        let before = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        File::options().write(true).open(&from).unwrap().set_modified(before).unwrap();
        let date = std::fs::metadata(&from).unwrap().modified().unwrap();
        rename_clip(&from, &to, &tags("W1AX_de_K3IT")).unwrap();
        assert!(!from.exists());
        let new = std::fs::read(&to).unwrap();
        let has = |s: &str| new.windows(s.len()).any(|w| w == s.as_bytes());
        assert!(has("W1AX_de_K3IT") && has("CQWWCW") && has("Qsorder by K3IT") && !has("W1AW"));
        assert!(tag_len(&old) > 0 && new[tag_len(&new)..] == old[tag_len(&old)..], "the same audio");
        assert_eq!(new[tag_len(&new)], 0xFF, "a frame follows the tags");
        assert_eq!(std::fs::metadata(&to).unwrap().modified().unwrap(), date);
        assert_eq!(id_of(&to).as_deref(), Some("0123456789abcdef0123456789abcdef"));

        // Files that are not ours are not touched inside.
        for (n, data) in
            [&b"\xFF\xFB no tags"[..], b"ID3\x03\0\0\0\0\x01\x05 too short", b"", b"ID3"].iter().enumerate()
        {
            let to = dir.join(format!("{n}.mp3"));
            std::fs::write(&from, data).unwrap();
            rename_clip(&from, &to, &tags("X")).unwrap();
            assert_eq!((std::fs::read(&to).unwrap(), from.exists()), (data.to_vec(), false));
            assert_eq!(id_of(&to), None);
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 6, "no other files are left");
        std::fs::remove_dir_all(dir).ok();
    }

    /// Everything written to /dev/full fails as on a full disk.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_full_disk_leaves_no_broken_clip() {
        let dir = std::env::temp_dir().join(format!("qsorder-enc-full-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink("/dev/full", dir.join("a.mp3.part")).unwrap();
        let tags = Tags::default();
        let write = || write_clip(&dir.join("a.mp3"), 8000, 11025, Channels::Stereo, &tone(8000), &tags);
        let e = format!("{:#}", write().unwrap_err());
        assert!(e.contains("No space left"), "{e}");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        write().unwrap();
        std::fs::remove_dir_all(dir).ok();
    }
}
