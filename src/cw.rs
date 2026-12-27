//! Reads the CW in a recording, to leave the dead air out of a copy of it.
//!
//! The decoder is that of ggmorse (https://github.com/ggerganov/ggmorse, commit 62e8679), rewritten in
//! Rust: it follows the strongest tone, and tries speeds and levels until dots, dashes and gaps have
//! the lengths they should have. Its numbers and its quirks are kept, so that it reads the same.
//!
//! ggmorse: MIT License, Copyright (c) 2021 Georgi Gerganov. Permission is hereby granted, free of
//! charge, to any person obtaining a copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
//! and to permit persons to whom the Software is furnished to do so, subject to the following
//! conditions: The above copyright notice and this permission notice shall be included in all copies
//! or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
//! KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
//! FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
//! LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//! OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//! THE SOFTWARE.

use std::{collections::VecDeque, f32::consts::TAU};

use crate::{
    encode::Channels,
    ring::Frame,
    waterfall::{fft, twiddles},
};

/// Samples per second that the decoder works with.
const RATE: usize = 4000;
/// Samples that are decoded at a time.
const STEP: usize = 128;
/// It looks at the last 3 seconds.
const WINDOW: usize = 3 * RATE;
/// Samples that tell the pitch,
const FFT: usize = 512;
/// and the strength of the tone.
const TONE: usize = 128;
/// Samples of tone strength in a window,
const STRENGTHS: usize = WINDOW - TONE;
/// taken together by this many.
const DOWN: usize = 8;
const POINTS: usize = STRENGTHS / DOWN;
const PITCH_HZ: std::ops::RangeInclusive<f32> = 200.0..=1200.0;
/// Speeds are counted from this one, in words per minute.
const SLOWEST: i32 = 5;

/// Codes and characters; 0 is a dot, 1 a dash.
const ALPHABET: [(&str, char); 53] = [
    ("01", 'A'),
    ("1000", 'B'),
    ("1010", 'C'),
    ("100", 'D'),
    ("0", 'E'),
    ("0010", 'F'),
    ("110", 'G'),
    ("0000", 'H'),
    ("00", 'I'),
    ("0111", 'J'),
    ("101", 'K'),
    ("0100", 'L'),
    ("11", 'M'),
    ("10", 'N'),
    ("111", 'O'),
    ("0110", 'P'),
    ("1101", 'Q'),
    ("010", 'R'),
    ("000", 'S'),
    ("1", 'T'),
    ("001", 'U'),
    ("0001", 'V'),
    ("011", 'W'),
    ("1001", 'X'),
    ("1011", 'Y'),
    ("1100", 'Z'),
    ("01111", '1'),
    ("00111", '2'),
    ("00011", '3'),
    ("00001", '4'),
    ("00000", '5'),
    ("10000", '6'),
    ("11000", '7'),
    ("11100", '8'),
    ("11110", '9'),
    ("11111", '0'),
    ("010101", '.'),
    ("110011", ','),
    ("001100", '?'),
    ("011110", '\''),
    ("101011", '!'),
    ("10010", '/'),
    ("10110", '('),
    ("101101", ')'),
    ("01000", '&'),
    ("111000", ':'),
    ("101010", ';'),
    ("10001", '='),
    ("01010", '+'),
    ("100001", '-'),
    ("001101", '_'),
    ("010010", '"'),
    ("011010", '@'),
];

/// Something that was sent, in seconds from the start of the audio.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// What `ch` takes of `frames`, at the decoder's rate. A triangle over two of its samples keeps what is
/// above 2 kHz out well enough: a receiver's CW filter passes next to nothing there.
pub fn samples(frames: &[Frame], ch: Channels, rate: u32) -> Vec<f32> {
    let step = rate as f64 / RATE as f64;
    let level = |f: &Frame| ch.of(f).iter().map(|s| *s as f32).sum::<f32>() / ch.of(f).len() as f32 / 32768.0;
    let sample = |n: usize| {
        let at = n as f64 * step;
        let from = (at - step).max(0.0).ceil() as usize;
        let (mut sum, mut weights) = (0.0, 0.0);
        for (i, f) in frames.iter().enumerate().take((at + step) as usize + 1).skip(from) {
            let weight = 1.0 - ((i as f64 - at).abs() / step) as f32;
            sum += weight * level(f);
            weights += weight;
        }
        if weights > 0.0 { sum / weights } else { 0.0 }
    };
    (0..(frames.len() as f64 / step) as usize).map(sample).collect()
}

/// A stretch of tone or of silence.
#[derive(Clone, Copy, Default)]
struct Interval {
    tone: bool,
    start: i32,
    end: i32,
    /// In dots.
    len: f32,
    /// Of a tone: 1 for a dash. Of silence: 1 within a character, 2 after one, 3 after a word, 0 if it
    /// is longer.
    kind: u8,
}

/// Cuts tone strengths into intervals, if a dot has `dot` points and tone is what is above `level`.
/// Returns how badly they fit.
fn fit(points: &[f32], dot: f32, level: f32, out: &mut Vec<Interval>) -> f32 {
    out.clear();
    let mut now = Interval { tone: points[0] > level, ..Interval::default() };
    for (i, p) in points.iter().enumerate().skip(1) {
        if (*p > level) != now.tone {
            now.end = i as i32;
            now.len = (now.end - now.start) as f32 / dot;
            out.push(now);
            now.tone = !now.tone;
            now.start = i as i32;
        }
    }
    now.end = points.len() as i32;
    out.push(now);
    for i in out.iter_mut() {
        i.kind = (i.tone && i.len > 2.0) as u8;
    }
    // The first and the last one are cut off by the window.
    let inner = 1..out.len().saturating_sub(1).max(1);
    let average = |out: &[Interval], kind: u8, otherwise: f32| {
        let lens = out[inner.clone()].iter().filter(|i| i.tone && i.kind == kind).map(|i| i.len);
        let (n, sum) = lens.fold((0, 0.0), |(n, sum), len| (n + 1, sum + len));
        if n > 0 { sum / n as f32 } else { otherwise }
    };
    let (dots, dashes) = if out.len() > 2 { (average(out, 0, 1.0), average(out, 1, 3.0)) } else { (1.0, 3.0) };
    if out.len() > 2 {
        for i in inner.clone().filter(|i| out[*i].tone).collect::<Vec<_>>() {
            let mut it = out[i];
            let mid = 0.5 * (it.start + it.end) as f32;
            it.len *= if it.kind == 0 { 1.0 / dots } else { 3.0 / dashes };
            it.start = (mid - 0.5 * it.len * dot) as i32;
            it.end = (mid + 0.5 * it.len * dot) as i32;
            out[i] = it;
            out[i - 1].end = it.start;
            out[i - 1].len = (it.start - out[i - 1].start) as f32 / dot;
            out[i + 1].start = it.end;
            out[i + 1].len = (out[i + 1].end - it.end) as f32 / dot;
        }
    }
    // Of dots, dashes and the gaps in characters: how many, and the sum of their errors.
    let mut errors = [(0, 0.0f32); 3];
    let mut add = |what: usize, error: f32| errors[what] = (errors[what].0 + 1, errors[what].1 + error);
    let off = |len: f32, should: f32| (len - should).powi(2);
    if out.len() > 2 {
        for it in &mut out[inner] {
            if it.tone {
                add(it.kind as usize, off(it.len, if it.kind == 0 { 1.0 } else { 3.0 }));
                continue;
            }
            it.kind = 0;
            if it.len < 8.0 {
                let (c1, c3, c7) = (off(it.len, 1.0), off(it.len, 3.0), off(it.len, 7.0));
                if c1 < c3 && c1 < c7 {
                    it.kind = 1;
                    add(2, c1);
                } else if c3 < c1 && c3 < c7 {
                    it.kind = 2;
                } else if c7 < c1 && c7 < c3 {
                    it.kind = 3;
                }
            }
        }
    }
    let cost = errors.iter().map(|(n, sum)| if *n == 0 { 100.0 } else { sum / *n as f32 }).sum::<f32>();
    if (2.5..=3.5).contains(&(dashes / dots)) { cost } else { cost + 100.0 }
}

/// The power of each frequency in `x`, up to half the sample rate.
fn spectrum(x: &[f32], hamming: &[f32], twiddles: &[(f32, f32)]) -> Vec<f32> {
    let mut f: Vec<_> = x.iter().zip(hamming).map(|(x, h)| (x * h, 0.0)).collect();
    fft(&mut f, twiddles);
    f[..FFT / 2].iter().map(|(re, im)| re * re + im * im).collect()
}

/// Collects characters into words.
#[derive(Default)]
struct Text {
    words: Vec<Word>,
    open: bool,
    /// Dots and dashes of the character that is being received, and when it began.
    code: String,
    began: f32,
}

impl Text {
    fn mark(&mut self, dash: bool, at: f32) {
        if self.code.is_empty() {
            self.began = at;
        }
        self.code.push(if dash { '1' } else { '0' });
    }

    fn character(&mut self, at: f32) {
        let c = ALPHABET.iter().find(|(code, _)| *code == self.code).map_or('?', |(_, c)| *c);
        let start = if self.code.is_empty() { at } else { self.began };
        self.code.clear();
        if !self.open {
            self.words.push(Word { start, end: at, text: String::new() });
            self.open = true;
        }
        if let Some(word) = self.words.last_mut() {
            word.text.push(c);
            word.end = at;
        }
    }
}

/// Reads the CW in `audio`, which has the decoder's rate (see `samples`).
pub fn decode(audio: &[f32]) -> Vec<Word> {
    let hamming = |n: usize| (0..n).map(|i| 0.54 - 0.46 * (TAU * i as f32 / n as f32).cos()).collect::<Vec<_>>();
    let (pitch_window, tone_window) = (hamming(FFT), hamming(TONE));
    let twiddles = twiddles(FFT);

    // A high-pass filter, after a window of silence.
    let angle = TAU * PITCH_HZ.start() / RATE as f32;
    let g = angle.cos() / (1.0 + angle.sin());
    let mut x = vec![0.0f32; WINDOW];
    let (mut last_in, mut last_out) = (0.0, 0.0);
    x.extend(audio.iter().map(|s| {
        last_out = (1.0 + g) / 2.0 * (s - last_in) + g * last_out;
        last_in = *s;
        last_out
    }));

    // How strong the tone `hz` is in the samples up to `end`.
    let strength = |x: &[f32], end: usize, hz: f32| {
        let (sin, cos) = (TAU * hz / RATE as f32).sin_cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for (x, h) in x[end - TONE..end].iter().zip(&tone_window) {
            (s1, s2) = ((x * h) as f64 + (2.0 * cos) as f64 * s1 - s2, s1);
        }
        let (re, im) = (s1 * cos as f64 - s2, s1 * sin as f64);
        (re * re + im * im) as f32
    };

    let mut strengths = vec![0.0f32; x.len()];
    let rows = 1 + (WINDOW - FFT) / STEP;
    let mut spectra = VecDeque::from(vec![vec![0.0f32; FFT / 2]; rows]);
    let mut points = vec![0.0f32; POINTS];
    let (mut tried, mut best) = (Vec::new(), Vec::new());
    let (mut pitch, mut wpm, mut level) = (0.0f32, 0, 0);
    let mut steady = 0; // steps with about the same speed
    let mut last_tone = false;
    let mut text = Text::default();

    for step in 0..audio.len() / STEP {
        let end = WINDOW + (step + 1) * STEP;

        // The strongest tone. ggmorse keeps the spectra in a ring, and takes the older half of them
        // whenever its newest one is in the second half of that.
        spectra.pop_front();
        spectra.push_back(spectrum(&x[end - FFT..end], &pitch_window, &twiddles));
        let head = (step + 1) % rows;
        let skip = if head + rows / 2 >= rows { rows - head } else { rows / 2 };
        let mut strongest = (0.0, 0.0);
        for bin in 0..FFT / 2 {
            let hz = bin as f32 * RATE as f32 / FFT as f32;
            if PITCH_HZ.contains(&hz) {
                let sum: f32 = spectra.iter().cycle().skip(skip).take(rows / 2).map(|s| s[bin]).sum();
                if sum > strongest.0 {
                    strongest = (sum, hz);
                }
            }
        }
        let hz = strongest.1;
        let changed = (hz - pitch).abs() > 50.0;
        pitch = hz;
        if changed {
            text.open = false;
            text.code.clear();
            last_tone = false;
        }
        let from = if changed { end - STRENGTHS } else { end - STEP };
        for (at, s) in strengths.iter_mut().enumerate().take(end).skip(from) {
            *s = strength(&x, at + 1, hz);
        }
        for (p, s) in points.iter_mut().zip(strengths[end - STRENGTHS..end].chunks(DOWN)) {
            *p = s.iter().sum::<f32>() / DOWN as f32;
        }
        let mean = points.iter().sum::<f32>() / POINTS as f32;

        // The speed and level that fit best: first roughly, then around those of the step before.
        let mut cost = 1e6;
        let (mut best_wpm, mut best_level) = (0, 0);
        let near = |wpm: i32| (wpm - SLOWEST).clamp(0, 50);
        let around = level.clamp(20, 80);
        let rough = (0..=50).step_by(10).flat_map(|s| (10..=90).step_by(20).map(move |l| (s, l)));
        let fine =
            (near(wpm - 2)..=near(wpm + 2)).flat_map(|s| (around - 10..=around + 10).step_by(2).map(move |l| (s, l)));
        for (s, l) in rough.chain(fine) {
            let dot = RATE as f32 * 1.2 / (SLOWEST + s) as f32 / DOWN as f32;
            let c = fit(&points, dot, 0.01 * mean * l as f32, &mut tried);
            if c < cost {
                (cost, best_wpm, best_level) = (c, SLOWEST + s, l);
                std::mem::swap(&mut tried, &mut best);
            }
        }
        if (best_wpm - wpm).abs() > 2 {
            steady = 0;
        }
        steady += 1;
        (wpm, level) = (best_wpm, best_level);

        // Once the speed is known, it reads near the end of the window.
        let steps = WINDOW / STEP;
        let (early, late) = (2 * steps / 6, 5 * steps / 6);
        let read = match steady {
            n if wpm >= 15 && n == steps => early..=late,
            n if wpm >= 15 && n > steps => late..=late,
            _ => early..=early,
        };
        let per_step = STEP / DOWN;
        let mut j = 0;
        for p in read.start() * per_step..(read.end() + 1) * per_step {
            while j + 1 < best.len() && p as i32 >= best[j].end {
                j += 1;
            }
            let it = best[j];
            if it.tone == last_tone {
                continue;
            }
            last_tone = it.tone;
            if cost >= 1.0 {
                continue;
            }
            // In the middle of the samples that it was measured with.
            let at = (end - STRENGTHS + p * DOWN) as f32 - (WINDOW + TONE / 2) as f32;
            let at = (at / RATE as f32).max(0.0);
            if it.tone {
                text.mark(it.kind == 1, at);
            } else if it.kind != 1 {
                text.character(at);
                text.open = it.kind == 2;
            }
        }
    }
    text.words
}

/// What is known of a QSO in CW.
pub struct Qso<'a> {
    pub mycall: &'a str,
    pub call: &'a str,
    /// The words of the exchanges.
    pub exchange: Vec<&'a str>,
    pub run: Option<bool>,
    /// When it was logged, in seconds from the start of the audio,
    pub logged: f32,
    /// and how much before that always belongs to it.
    pub pre: f32,
}

/// The exchange is sent at most this many seconds before the QSO is logged, and as many after.
const EXCHANGE: f32 = 15.0;
/// Calls that are at most this many seconds apart belong together.
const PAUSE: f32 = 12.0;
/// The last call comes at most this long before the exchange that was read. If that is only mine, the
/// other station's lies between them.
const REPLY: f32 = 20.0;
/// Seconds that are kept before a call,
const LEAD: f32 = 4.0;
/// and after one that led to nothing yet.
const ANSWER: f32 = 6.0;
/// Seconds of silence where dead air was left out.
const SEAM: f32 = 0.4;
/// It is not worth a copy to leave out less than this.
const WORTH_IT: f32 = 15.0;

/// How many characters differ, are missing or are too many.
fn distance(a: &str, b: &str) -> usize {
    let mut row: Vec<usize> = (0..=b.chars().count()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diagonal = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.chars().enumerate() {
            let changed = diagonal + (x != y) as usize;
            diagonal = row[j + 1];
            row[j + 1] = changed.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row.last().copied().unwrap_or_default()
}

/// Whether `heard` is `part` of an exchange. Numbers often go out cut: 5NN for 599, T5 for 05.
fn is_part(part: &str, heard: &str) -> bool {
    let whole = |c: char| match c {
        'T' | 'O' => '0',
        'N' => '9',
        'A' => '1',
        c => c,
    };
    // A single character is heard everywhere.
    part.len() > 1
        && (part.eq_ignore_ascii_case(heard)
            || part.bytes().all(|b| b.is_ascii_digit()) && heard.chars().map(whole).eq(part.chars()))
}

/// The parts of a recording of `secs` seconds without the dead air, in seconds: each time that the call
/// was sent, and from the last calls on all of it. `None` if there is no telling where the QSO begins: if
/// the exchange is not found near the end, or no call just before it.
pub fn parts(words: &[Word], qso: &Qso, secs: f32) -> Option<Vec<(f32, f32)>> {
    let is_exchange = |w: &&Word| {
        let known = qso.exchange.iter().chain(&["599"]).any(|part| is_part(part, &w.text));
        (w.start - qso.logged).abs() <= EXCHANGE && known
    };
    let exchange = words.iter().find(is_exchange)?.start;

    // In search and pounce only my own call tells when I began. Running, I send it all the time, so rather
    // the other one; but not everybody sends it, and then the QSO began after my last CQ.
    let calls_of = |call: &str| -> Vec<&Word> {
        let call = call.to_ascii_uppercase();
        let is_it = |w: &&Word| distance(&w.text, &call) <= (call.len() / 4).max(1);
        words.iter().filter(|w| w.start < exchange).filter(is_it).collect()
    };
    let wanted: &[&str] = if qso.run == Some(true) { &[qso.call, qso.mycall] } else { &[qso.mycall] };
    let near = |calls: &Vec<&Word>| calls.last().is_some_and(|w| exchange - w.start <= REPLY);
    let calls = wanted.iter().map(|call| calls_of(call)).find(near)?;

    let mut start = exchange;
    for call in calls.iter().rev() {
        if start - call.start > PAUSE {
            break;
        }
        start = call.start;
    }
    let start = (start - LEAD).min(qso.logged - qso.pre).max(0.0);

    let mut parts: Vec<(f32, f32)> = vec![];
    let earlier = calls.iter().map(|w| ((w.start - LEAD).max(0.0), w.end + ANSWER)).filter(|p| p.0 < start);
    for (from, to) in earlier.chain([(start, secs)]) {
        match parts.last_mut() {
            Some(last) if from <= last.1 + 1.0 => last.1 = last.1.max(to),
            _ => parts.push((from, to)),
        }
    }
    let kept: f32 = parts.iter().map(|(from, to)| to - from).sum();
    (secs - kept >= WORTH_IT).then_some(parts)
}

/// `frames` without the dead air, if there is enough of it to be worth it.
pub fn without_dead_air(frames: &[Frame], ch: Channels, rate: u32, qso: &Qso) -> Option<Vec<Frame>> {
    if qso.logged - qso.pre < WORTH_IT {
        return None; // whatever was sent
    }
    let parts = parts(&decode(&samples(frames, ch, rate)), qso, frames.len() as f32 / rate as f32)?;
    let at = |secs: f32| ((secs * rate as f32) as usize).min(frames.len());
    let mut out = vec![];
    for (from, to) in parts {
        if !out.is_empty() {
            out.resize(out.len() + at(SEAM), Frame::default());
        }
        out.extend_from_slice(&frames[at(from)..at(to)]);
    }
    Some(out)
}

/// `text` as a tone, for tests. A dot takes 1.2 s divided by the speed.
#[cfg(test)]
pub fn send(text: &str, wpm: f32, rate: u32) -> Vec<Frame> {
    let dot = (rate as f32 * 1.2 / wpm) as usize;
    let mut out: Vec<Frame> = vec![];
    for c in text.chars() {
        let Some((code, _)) = ALPHABET.iter().find(|(_, x)| *x == c) else {
            out.resize(out.len() + 4 * dot, Frame::default()); // 3 are there already
            continue;
        };
        for mark in code.chars() {
            let len = if mark == '1' { 3 * dot } else { dot };
            out.extend((0..len).map(|i| {
                let edge = (i.min(len - i) as f32 / (rate as f32 * 0.005)).min(1.0);
                [((i as f32 * 600.0 * TAU / rate as f32).sin() * 8000.0 * edge) as i16; 2]
            }));
            out.resize(out.len() + dot, Frame::default());
        }
        out.resize(out.len() + 2 * dot, Frame::default());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(start: f32, text: &str) -> Word {
        Word { start, end: start + 1.0, text: text.into() }
    }

    fn qso(logged: f32) -> Qso<'static> {
        Qso { mycall: "NY4I", call: "W1AW/0IA", exchange: vec!["IA"], run: Some(false), logged, pre: 10.0 }
    }

    #[test]
    fn reads_cw() {
        for (wpm, rate) in [(20.0, 48000), (28.0, 11025)] {
            let mut audio = vec![Frame::default(); rate as usize * 4];
            audio.extend(send("NY4I NY4I 5NN IA TU 5NN FL", wpm, rate));
            audio.resize(audio.len() + rate as usize * 4, Frame::default());
            let words = decode(&samples(&audio, Channels::Stereo, rate));
            let text: Vec<_> = words.iter().map(|w| &*w.text).collect();
            assert!(text.ends_with(&["NY4I", "5NN", "IA", "TU", "5NN", "FL"]), "{wpm} wpm: {text:?}");
            // N takes 5 dots; two calls and their gaps are 2 * (31 + 3 * 3 + 7) less the last.
            let exchange = &words[words.len() - 5];
            let before = send("NY4I NY4I ", wpm, rate).len() as f32 / rate as f32;
            assert!((exchange.start - 4.0 - before).abs() < 0.15, "{wpm} wpm: {exchange:?}, {before}");
        }
        assert!(decode(&[]).is_empty() && decode(&vec![0.0; 40_000]).iter().all(|w| w.text.contains('?')));
    }

    #[test]
    fn noise_does_no_harm() {
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            [(seed >> 17) as i16 - 16384; 2]
        };
        let audio: Vec<Frame> = (0..8000 * 20).map(|_| noise()).collect();
        assert_eq!(without_dead_air(&audio, Channels::Left, 8000, &qso(500.0)), None);
        decode(&samples(&audio[..5], Channels::Stereo, 8000));
    }

    #[test]
    fn leaves_out_the_dead_air() {
        // As it was sent: NY4I and W1AW/0IA, 2026-12-26.
        let words = [
            word(2.0, "?Y4I"),
            word(8.0, "NY4I"),
            word(68.0, "KG7"),
            word(109.0, "5NN"),
            word(117.0, "W?AW/0"),
            word(121.0, "NY4I"),
            word(130.0, "NY4I"),
            word(132.0, "NCY4I"),
            word(136.0, "5NN"),
            word(137.0, "IA"),
            word(139.0, "TU"),
            word(141.0, "5NN"),
            word(142.0, "FL"),
        ];
        assert_eq!(parts(&words, &qso(139.0), 149.0), Some(vec![(0.0, 15.0), (117.0, 149.0)]));
        assert_eq!(parts(&words[8..], &qso(139.0), 149.0), None, "no call");
        assert_eq!(parts(&[&words[..2], &words[8..]].concat(), &qso(139.0), 149.0), None, "no call just before it");
        assert_eq!(parts(&words[..8], &qso(139.0), 149.0), None, "no exchange");
        assert_eq!(parts(&words, &qso(139.0 + 60.0), 209.0), None, "not at the time it was logged");
        let late = |w: &Word| Word { start: w.start - 110.0, end: w.end - 110.0, ..w.clone() };
        let short: Vec<Word> = words.iter().filter(|w| w.start > 110.0).map(late).collect();
        assert_eq!(parts(&short, &qso(29.0), 39.0), None, "nothing to leave out");
        // Running: my call is in each CQ, so the other one counts.
        let words = [word(50.0, "NY4I"), word(60.0, "NY4I"), word(62.0, "W1AW/0IA"), word(66.0, "5NN")];
        let running = Qso { run: Some(true), ..qso(70.0) };
        assert_eq!(parts(&words, &running, 80.0), Some(vec![(58.0, 80.0)]));
        // They did not send it, or it was not read: from my last CQs.
        let words = [word(20.0, "NY4I"), word(50.0, "NY4I"), word(60.0, "NY4I"), word(66.0, "5NN")];
        assert_eq!(parts(&words, &running, 80.0), Some(vec![(16.0, 27.0), (46.0, 80.0)]));
        // N9ANA, 2026-12-26: their exchange was not read.
        let words = [word(28.0, "EINY4I"), word(39.0, "NY4I"), word(42.0, "?Y4I"), word(57.0, "5NN"), word(60.0, "FL")];
        assert_eq!(parts(&words, &qso(55.0), 65.0), Some(vec![(35.0, 65.0)]));
        // In search and pounce theirs does not tell whether I called before.
        let words = [word(58.0, "W1AW/0IA"), word(66.0, "5NN")];
        assert_eq!(parts(&words, &qso(70.0), 80.0), None);
    }

    #[test]
    fn knows_cut_numbers() {
        for (part, heard) in [("599", "5NN"), ("599", "599"), ("05", "T5"), ("109", "ATN"), ("fl", "FL"), ("3A", "3A")]
        {
            assert!(is_part(part, heard), "{part} {heard}");
        }
        for (part, heard) in [("599", "NN"), ("9", "N"), ("NH", "9H"), ("05", "5"), ("", "")] {
            assert!(!is_part(part, heard), "{part} {heard}");
        }
    }

    #[test]
    fn counts_differences() {
        let cases = [("NY4I", "NY4I", 0), ("NCY4I", "NY4I", 1), ("?Y4I", "NY4I", 1), ("", "AB", 2), ("5NN", "NY4I", 4)];
        for (a, b, n) in cases {
            assert_eq!(distance(a, b), n, "{a} {b}");
        }
    }
}
