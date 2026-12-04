use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub start_ms: u64,
    pub end_ms: u64,
    pub lang: String,
    pub source: String,
    pub translation: String,
    /// Who said it, when speakers are told apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<u32>,
}

/// "A", "B", … for speaker 0, 1, …
pub fn speaker_label(n: u32) -> String {
    let (letter, round) = ((b'A' + (n % 26) as u8) as char, n / 26);
    if round == 0 { letter.to_string() } else { format!("{letter}{round}") }
}

fn ts(ms: u64) -> String {
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

pub fn to_srt(entries: &[Entry], with_source: bool) -> String {
    entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let who = e.speaker.map_or(String::new(), |n| format!("[{}] ", speaker_label(n)));
            let body = if with_source && e.source != e.translation { format!("{who}{}\n{who}{}", e.source, e.translation) } else { format!("{who}{}", e.translation) };
            format!("{}\n{} --> {}\n{}\n", i + 1, ts(e.start_ms), ts(e.end_ms), body)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn to_txt(entries: &[Entry]) -> String {
    entries
        .iter()
        .map(|e| {
            let t = &ts(e.start_ms)[..8];
            // With translation off the two are the same text: print it once.
            if e.source == e.translation { format!("[{t}] {}\n", e.source) } else { format!("[{t}] {}\n    {}\n", e.source, e.translation) }
        })
        .collect()
}

/// `YYYY-MM-DD_HH-MM-SS` in UTC for a Unix time (std has no calendar; this is Hinnant's civil-from-days).
pub fn utc_stamp(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!("{y:04}-{m:02}-{d:02}_{:02}-{:02}-{:02}", rem / 3600, rem / 60 % 60, rem % 60)
}

/// One session's transcript file, rewritten in full (so a crash loses at most `every`) at most
/// every `every` unless forced. The name is the start time in UTC; nothing is written until
/// there is something to say.
pub struct TranscriptLog {
    path: PathBuf,
    last: Option<Instant>,
    every: Duration,
}

impl TranscriptLog {
    pub fn new(dir: &Path, every: Duration) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        Self { path: dir.join(format!("transcript-{}-UTC.txt", utc_stamp(now))), last: None, every }
    }

    pub fn save(&mut self, entries: &[Entry], force: bool) -> std::io::Result<()> {
        if entries.is_empty() || (!force && self.last.is_some_and(|t| t.elapsed() < self.every)) {
            return Ok(());
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&self.path, to_txt(entries))?;
        self.last = Some(Instant::now());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt_format() {
        let e = [Entry { start_ms: 3_723_004, end_ms: 3_725_000, lang: "en".into(), source: "Hi".into(), translation: "やあ".into(), speaker: None }];
        assert_eq!(to_srt(&e, true), "1\n01:02:03,004 --> 01:02:05,000\nHi\nやあ\n");
        let e = [Entry { speaker: Some(1), ..e[0].clone() }];
        assert_eq!(to_srt(&e, false), "1\n01:02:03,004 --> 01:02:05,000\n[B] やあ\n");
    }

    #[test]
    fn same_source_and_translation_print_once() {
        let e = [Entry { start_ms: 1000, end_ms: 2000, lang: "en".into(), source: "Hi".into(), translation: "Hi".into(), speaker: None }];
        assert_eq!(to_txt(&e), "[00:00:01] Hi\n");
        assert_eq!(to_srt(&e, true), "1\n00:00:01,000 --> 00:00:02,000\nHi\n");
    }

    #[test]
    fn utc_stamp_known_dates() {
        assert_eq!(utc_stamp(0), "1970-01-01_00-00-00");
        assert_eq!(utc_stamp(1_000_000_000), "2001-09-09_01-46-40");
        assert_eq!(utc_stamp(1_709_164_800 + 86_399), "2024-02-29_23-59-59");
    }

    #[test]
    fn transcript_log_throttles_and_forces() {
        let dir = std::env::temp_dir().join(format!("os-tlog-{}", std::process::id()));
        let mut log = TranscriptLog::new(&dir, Duration::from_secs(3600));
        let mut e = vec![Entry { start_ms: 0, end_ms: 1, lang: "en".into(), source: "a".into(), translation: "a".into(), speaker: None }];
        log.save(&[], true).unwrap();
        assert!(!dir.exists(), "nothing is written before there is a caption");
        log.save(&e, false).unwrap();
        e.push(Entry { source: "b".into(), translation: "b".into(), ..e[0].clone() });
        log.save(&e, false).unwrap();
        assert_eq!(std::fs::read_to_string(&log.path).unwrap(), "[00:00:00] a\n", "second save inside the interval is skipped");
        log.save(&e, true).unwrap();
        assert_eq!(std::fs::read_to_string(&log.path).unwrap(), "[00:00:00] a\n[00:00:00] b\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
