//! Linux system audio: the monitor of an output, read through `parec`.
//! PulseAudio and PipeWire (pipewire-pulse) both serve it, and `parec` converts to 16 kHz mono f32
//! for us, so there is no extra audio dependency. Needs `pulseaudio-utils` (or `pipewire-pulse`'s
//! equivalent) for `parec` and `pactl`.
// ponytail: one child process per session; per-app capture would need pw-record --target <node>.
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

/// Names of the monitor sources, e.g. `alsa_output.pci-0000_00_1f.3.analog-stereo.monitor`.
pub fn monitors() -> Vec<String> {
    let Ok(out) = Command::new("pactl").args(["list", "short", "sources"]).output() else { return Vec::new() };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split('\t').nth(1))
        .filter(|n| n.ends_with(".monitor"))
        .map(String::from)
        .collect()
}

pub fn start(device: Option<&str>, tx: Sender<Vec<f32>>) -> Result<Arc<AtomicBool>, String> {
    let mut child = Command::new("parec")
        .args(["--format=float32le", "--rate=16000", "--channels=1", "--latency-msec=100"])
        .arg(format!("--device={}", device.unwrap_or("@DEFAULT_MONITOR@")))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("could not run parec ({e}); install pulseaudio-utils"))?;
    let mut out = child.stdout.take().ok_or("parec has no stdout")?;
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    // The read below blocks while the output is idle, so the child is killed from here, which ends the read.
    std::thread::spawn(move || {
        while !flag.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    });
    std::thread::spawn(move || {
        let mut buf = [0u8; 4 * 1600];
        // A read can end mid-sample; keep the tail so the stream stays 4-byte aligned.
        let mut pending: Vec<u8> = Vec::new();
        while let Ok(n) = out.read(&mut buf) {
            if n == 0 {
                break;
            }
            pending.extend_from_slice(&buf[..n]);
            let whole = pending.len() / 4 * 4;
            let samples: Vec<f32> = pending[..whole].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            pending.drain(..whole);
            if !samples.is_empty() && tx.send(samples).is_err() {
                break;
            }
        }
    });
    Ok(stop)
}
