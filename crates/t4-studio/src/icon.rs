//! A small procedural window icon (no binary assets in the repository).

use eframe::egui::IconData;

const SIZE: usize = 64;

pub fn app_icon() -> IconData {
    let mut rgba = vec![0u8; SIZE * SIZE * 4];
    let bg = [0x10u8, 0x16, 0x1b, 0xff];
    let border = [0x2a, 0x3a, 0x34, 0xff];
    let accent = [0x3d, 0xdc, 0x97, 0xff];

    // Rounded background.
    for y in 0..SIZE {
        for x in 0..SIZE {
            if in_round_rect(x, y, 2, 2, 61, 61, 14) {
                put(&mut rgba, x, y, bg);
            }
        }
    }
    // Hairline ring.
    for y in 0..SIZE {
        for x in 0..SIZE {
            let outer = in_round_rect(x, y, 2, 2, 61, 61, 14);
            let inner = in_round_rect(x, y, 4, 4, 59, 59, 12);
            if outer && !inner {
                put(&mut rgba, x, y, border);
            }
        }
    }
    // "T"
    fill_rect(&mut rgba, 12, 18, 20, 5, accent);
    fill_rect(&mut rgba, 19, 18, 6, 28, accent);
    // "4"
    fill_rect(&mut rgba, 38, 18, 6, 28, accent);
    fill_rect(&mut rgba, 32, 33, 21, 5, accent);
    fill_rect(&mut rgba, 47, 18, 6, 28, accent);

    IconData {
        rgba,
        width: SIZE as u32,
        height: SIZE as u32,
    }
}

fn in_round_rect(x: usize, y: usize, x0: usize, y0: usize, x1: usize, y1: usize, r: usize) -> bool {
    if x < x0 || x > x1 || y < y0 || y > y1 {
        return false;
    }
    let (cx, cy) = if x < x0 + r && y < y0 + r {
        (x0 + r, y0 + r)
    } else if x > x1 - r && y < y0 + r {
        (x1 - r, y0 + r)
    } else if x < x0 + r && y > y1 - r {
        (x0 + r, y1 - r)
    } else if x > x1 - r && y > y1 - r {
        (x1 - r, y1 - r)
    } else {
        return true;
    };
    let dx = x as i64 - cx as i64;
    let dy = y as i64 - cy as i64;
    dx * dx + dy * dy <= (r * r) as i64
}

fn fill_rect(rgba: &mut [u8], x: usize, y: usize, w: usize, h: usize, color: [u8; 4]) {
    for yy in y..(y + h).min(SIZE) {
        for xx in x..(x + w).min(SIZE) {
            put(rgba, xx, yy, color);
        }
    }
}

fn put(rgba: &mut [u8], x: usize, y: usize, color: [u8; 4]) {
    let i = (y * SIZE + x) * 4;
    rgba[i..i + 4].copy_from_slice(&color);
}
