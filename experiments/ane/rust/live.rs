// DS4 retains session ownership. Negative due times represent active (-1)
// and completed (-2) requests. The only writer to a reservation is the
// prefill worker, and the caller fences it before reuse or consumption.
#[cfg(not(test))]
use std::{ffi::c_void, sync::mpsc, thread};

fn ready(due: &[f64], now: f64, cap: usize) -> Vec<i32> {
    let mut ids: Vec<_> = (0..due.len())
        .filter(|&i| (0.0..=now).contains(&due[i]))
        .collect();
    ids.sort_by(|&i, &j| due[i].total_cmp(&due[j]));
    ids.into_iter().take(cap).map(|i| i as i32).collect()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rs_ready(
    times: *const f64,
    count: i32,
    now: f64,
    cap: i32,
    out: *mut i32,
) -> i32 {
    assert!((1..=32).contains(&count) && (1..=32).contains(&cap));
    let ids = ready(
        unsafe { std::slice::from_raw_parts(times, count as usize) },
        now,
        cap as usize,
    );
    unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), out, ids.len()) };
    ids.len() as i32
}

// Each set bit represents a live decode slot. Preserve original session
// order for parity with the Metal control and the trace replay.
fn compact(mut active: u32, bank: u32, width: u32, out: &mut [i32]) -> usize {
    let offset = bank * width;
    active = (active >> offset) & (u32::MAX >> (32 - width));
    let mut n = 0;
    while active != 0 {
        out[n] = (offset + active.trailing_zeros()) as i32;
        n += 1;
        active &= active - 1;
    }
    n
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rs_decode(active: u32, bank: u32, width: u32, out: *mut i32) -> i32 {
    assert!(bank <= 1 && (1..=32).contains(&width) && (bank + 1) * width <= 32);
    // The caller supplies uninitialized output storage.
    let mut ids = [0; 32];
    let n = compact(active, bank, width, &mut ids);
    unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), out, n) };
    n as i32
}

#[cfg(not(test))]
mod worker {
    use super::*;
    unsafe extern "C" {
        fn live_gather(engine: *const c_void, rows: *const u32, n: i32, planes: *mut f32) -> bool;
        fn live_front(n: i32, planes: *mut f32) -> f64;
        fn live_time() -> f64;
    }

    struct Job {
        engine: *const c_void,
        rows: *const u32,
        n: i32,
        planes: *mut f32,
    }
    // SAFETY: DS4 holds the model and immutable IDs until completion and
    // grants the worker exclusive access to the planes until rs_finish.
    unsafe impl Send for Job {}
    struct Queue {
        tx: mpsc::SyncSender<Job>,
        rx: mpsc::Receiver<[f64; 4]>,
        join: thread::JoinHandle<()>,
        busy: bool,
    }
    #[unsafe(no_mangle)]
    extern "C" fn rs_open() -> *mut Queue {
        let (tx, work) = mpsc::sync_channel::<Job>(1);
        let (done, rx) = mpsc::sync_channel(1);
        let join = thread::spawn(move || {
            for j in work {
                unsafe {
                    let begin = live_time();
                    assert!(live_gather(j.engine, j.rows, j.n, j.planes));
                    let gathered = live_time();
                    let core = live_front(j.n, j.planes);
                    done.send([begin, live_time(), core, gathered - begin])
                        .unwrap();
                }
            }
        });
        Box::into_raw(Box::new(Queue {
            tx,
            rx,
            join,
            busy: false,
        }))
    }
    #[unsafe(no_mangle)]
    unsafe extern "C" fn rs_submit(
        q: *mut Queue,
        engine: *const c_void,
        rows: *const u32,
        n: i32,
        planes: *mut f32,
    ) {
        let q = unsafe { &mut *q };
        assert!(!q.busy && (1..=32).contains(&n));
        q.busy = true;
        q.tx.send(Job {
            engine,
            rows,
            n,
            planes,
        })
        .unwrap();
    }
    #[unsafe(no_mangle)]
    unsafe extern "C" fn rs_finish(q: *mut Queue, times: *mut f64) {
        let q = unsafe { &mut *q };
        assert!(q.busy);
        let stamps = q.rx.recv().unwrap();
        unsafe { std::ptr::copy_nonoverlapping(stamps.as_ptr(), times, 4) };
        q.busy = false;
    }
    #[unsafe(no_mangle)]
    unsafe extern "C" fn rs_close(q: *mut Queue) {
        let q = unsafe { Box::from_raw(q) };
        assert!(!q.busy);
        drop(q.tx);
        q.join.join().unwrap();
    }
}

#[test]
fn order_and_bound() {
    assert_eq!(ready(&[0.3, -1., 0., 0., 0.1, -2., 0.2], 0.2, 3), [2, 3, 4]);
    assert_eq!(ready(&[0.4, 0.3, -1.], 0.3, 2), [1]);
}
#[test]
fn holes_and_last_slot() {
    let mut out = [0; 16];
    let bits = 0x80010002;
    assert_eq!(compact(bits, 0, 16, &mut out), 1);
    assert_eq!(out[0], 1);
    assert_eq!(compact(bits, 1, 16, &mut out), 2);
    assert_eq!(out[..2], [16, 31]);
    assert_eq!(compact(0, 0, 4, &mut out), 0);
}

#[test]
fn wide_reservation_preserves_order_and_bounds() {
    let mut due = [0.1; 32];
    due[31] = 0.;
    let mut ids = [-1; 17];
    let n = unsafe { rs_ready(due.as_ptr(), 32, 0.1, 16, ids.as_mut_ptr()) };
    assert_eq!(n, 16);
    assert_eq!(ids[0], 31);
    assert_eq!(&ids[1..16], &(0..15).collect::<Vec<_>>());
    assert_eq!(ids[16], -1);
}

#[test]
fn merged_decode_includes_highest_bit() {
    let mut out = [-1; 32];
    assert_eq!(unsafe { rs_decode(u32::MAX, 0, 32, out.as_mut_ptr()) }, 32);
    assert_eq!(out, std::array::from_fn(|i| i as i32));
}

#[test]
fn full_reservation_is_bounded() {
    let due = [0.; 32];
    let mut ids = [-1; 33];
    let n = unsafe { rs_ready(due.as_ptr(), 32, 0., 32, ids.as_mut_ptr()) };
    assert_eq!(n, 32);
    assert_eq!(ids[31], 31);
    assert_eq!(ids[32], -1);
}
