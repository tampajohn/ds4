// Standalone runner. Only the window boundaries and validation use pipes/files.
use std::{
    fs,
    io::{self, BufRead, Write},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
const X: usize = 128 * 2048;
const Y: usize = 128 * 4096;
const W: usize = 4096 * 2048;
unsafe extern "C" {
    fn supported() -> i32;
    fn multiply(x: *const u16, w: *const u16, y: *mut f32, jobs: i32);
    fn gpu_init(x: *const u16, w: *const u16);
    fn gpu_run(first: i32, count: i32, out: *mut f32);
    fn gate_init(path: *const i8);
    fn gate_start(index: i32, convert: i32, x: *const u16, out: *mut f32);
    fn gate_wait() -> f64;
    fn clock_gettime_nsec_np(clock: i32) -> u64;
}
fn now() -> f64 {
    unsafe { clock_gettime_nsec_np(8) as f64 * 1e-9 }
} // Darwin CLOCK_UPTIME_RAW
fn load(name: &str, n: usize) -> Vec<u16> {
    let mut v = vec![0u16; n];
    // u16 accepts every bit pattern. All fixtures are native little endian.
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), 2 * n) };
    let f = fs::File::open(name).unwrap();
    assert_eq!(f.metadata().unwrap().len(), 2 * n as u64);
    io::Read::read_exact(&mut &f, b).unwrap();
    v
}
struct Worker {
    x: Vec<u16>,
    xf: Vec<u16>,
    xp: Vec<u16>,
    w: Vec<u16>,
    residual: Vec<u16>,
    y: Vec<f32>,
    z: Vec<f32>,
}
impl Worker {
    fn new(k: char) -> Self {
        let x = load("x", X);
        let mut s = Self {
            x,
            xf: vec![],
            xp: vec![],
            w: vec![],
            residual: vec![],
            y: vec![0.; 30 * Y],
            z: vec![0.; Y],
        };
        match k {
            'G' => unsafe { gpu_init(s.x.as_ptr(), load("w", 30 * W).as_ptr()) },
            'S' => {
                assert_eq!(unsafe { supported() }, 1);
                s.xp = load("xp", X);
                s.w = load("wp", 30 * W);
            }
            'A' => {
                s.xf = load("xf", 2 * X);
                s.xp = load("xp", X);
                s.residual = load("res", 30 * W);
                unsafe { gate_init(c"../single".as_ptr()) }
            }
            _ => unreachable!(),
        }
        s
    }
    // Exactly one worker owns each backend. gate_wait must precede reading z,
    // writing a new request, or freeing either buffer.
    fn run(&mut self, k: char, j: usize, check: bool) -> f64 {
        let dst = self.y.as_mut_ptr();
        unsafe {
            match k {
                'G' | 'Q' => gpu_run(
                    j as i32,
                    if k == 'Q' { 30 } else { 1 },
                    if check { dst } else { std::ptr::null_mut() },
                ),
                'S' => multiply(self.xp.as_ptr(), self.w[j * W..].as_ptr(), dst, 16),
                'A' | 'C' | 'R' => {
                    let src = if k == 'C' { &self.xf } else { &self.x };
                    gate_start(
                        j as i32,
                        (k == 'C') as i32,
                        src.as_ptr(),
                        self.z.as_mut_ptr(),
                    );
                    if k == 'R' {
                        multiply(self.xp.as_ptr(), self.residual[j * W..].as_ptr(), dst, 16);
                    }
                    let t = gate_wait();
                    if k == 'R' {
                        for (a, b) in self.y[..Y].iter_mut().zip(&self.z) {
                            *a += *b;
                        }
                    } else if check {
                        self.y[..Y].copy_from_slice(&self.z);
                    }
                    return t;
                }
                _ => unreachable!(),
            }
        }
        0.
    }
    fn verify(&mut self, k: char) {
        let mut f = fs::File::create(format!("{k}.out")).unwrap();
        let n = if k == 'Q' { 30 } else { 1 };
        for j in (0..30).step_by(n) {
            self.run(k, j, true);
            f.write_all(unsafe {
                std::slice::from_raw_parts(self.y.as_ptr().cast::<u8>(), n * Y * 4)
            })
            .unwrap();
        }
    }
    fn measure(&mut self, k: char, start: f64, end: f64) -> String {
        let step = if k == 'Q' { 30 } else { 1 };
        let mut n = 0;
        let mut core = 0.;
        let mut calls = 0.;
        thread::sleep(Duration::from_secs_f64((start - now()).max(0.)));
        let t = now();
        while now() < end {
            let before = Instant::now();
            core += self.run(k, n % 30, false);
            calls += before.elapsed().as_secs_f64();
            n += step;
        }
        let elapsed = now() - t;
        format!("{k} {n} {elapsed} {} {calls} {core}", t - start)
    }
}
fn main() {
    let (reply, rx) = mpsc::channel();
    let mut threads = vec![];
    for modes in ["GQ", "S", "ACR"] {
        let (tx, requests) = mpsc::channel::<(char, f64, f64)>();
        let send = reply.clone();
        let handle = thread::spawn(move || {
            let mut w = Worker::new(modes.chars().next().unwrap());
            for k in modes.chars() {
                w.verify(k);
            }
            send.send(String::new()).unwrap();
            for (k, start, end) in requests {
                send.send(w.measure(k, start, end)).unwrap();
            }
            if modes == "ACR" {
                unsafe {
                    gate_start(-1, 0, w.x.as_ptr(), w.z.as_mut_ptr());
                    gate_wait();
                }
            }
        });
        threads.push((modes, tx, handle));
    }
    drop(reply);
    for _ in 0..3 {
        rx.recv().unwrap();
    }
    println!("ready {}", now());
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut p = line.split_whitespace();
        let mode = p.next().unwrap();
        let start = p.next().unwrap().parse().unwrap();
        let end = p.next().unwrap().parse().unwrap();
        for k in mode.chars() {
            threads
                .iter()
                .find(|t| t.0.contains(k))
                .unwrap()
                .1
                .send((k, start, end))
                .unwrap();
        }
        for _ in mode.chars() {
            println!("{}", rx.recv().unwrap());
        }
    }
    for (_, tx, h) in threads {
        drop(tx);
        h.join().unwrap();
    }
}
