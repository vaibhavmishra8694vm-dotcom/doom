//! Crisp 5x7 bitmap font renderer in pure Rust.

use crate::math::blend_u8;

/// Returns 7 rows of 5-bit glyph bitmaps (MSB on left: bit 4 = column 0).
pub fn glyph(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b11100],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00010, 0b00100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '*' => [0b00100, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00100],
        '?' => [0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0b00000, 0b00100],
        _ => [0; 7],
    }
}

pub fn text_width(text: &str, scale: usize) -> usize {
    if text.is_empty() {
        return 0;
    }
    text.chars().count() * 6 * scale - scale
}

pub fn draw_text(
    fb: &mut [u32],
    w: usize,
    h: usize,
    text: &str,
    x: i32,
    y: i32,
    scale: usize,
    color: u32,
) {
    let mut cx = x;
    for ch in text.chars() {
        let rows = glyph(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        let py = y + (ry * scale + sy) as i32;
                        if py < 0 || py >= h as i32 {
                            continue;
                        }
                        for sx in 0..scale {
                            let px = cx + (rx * scale + sx) as i32;
                            if px >= 0 && px < w as i32 {
                                fb[py as usize * w + px as usize] = color;
                            }
                        }
                    }
                }
            }
        }
        cx += (6 * scale) as i32;
    }
}

pub fn draw_text_shadow(
    fb: &mut [u32],
    w: usize,
    h: usize,
    text: &str,
    x: i32,
    y: i32,
    scale: usize,
    color: u32,
    shadow: u32,
) {
    let off = (scale as i32).max(1);
    draw_text(fb, w, h, text, x + off, y + off, scale, shadow);
    draw_text(fb, w, h, text, x, y, scale, color);
}

pub fn draw_text_centered(
    fb: &mut [u32],
    w: usize,
    h: usize,
    text: &str,
    y: i32,
    scale: usize,
    color: u32,
    shadow: u32,
) {
    let tw = text_width(text, scale) as i32;
    let x = (w as i32 - tw) / 2;
    draw_text_shadow(fb, w, h, text, x, y, scale, color, shadow);
}

/// Draw crisp molten-gradient text (great for DOOM logo).
pub fn draw_text_gradient_centered(
    fb: &mut [u32],
    w: usize,
    h: usize,
    text: &str,
    y: i32,
    scale: usize,
    top_color: u32,
    mid_color: u32,
    bot_color: u32,
    shadow: u32,
) {
    let tw = text_width(text, scale) as i32;
    let x0 = (w as i32 - tw) / 2;
    let off = (scale as i32).max(2).min(4);
    draw_text(fb, w, h, text, x0 + off, y + off, scale, shadow);
    draw_text(fb, w, h, text, x0 - 1, y, scale, 0x220806);
    draw_text(fb, w, h, text, x0 + 1, y, scale, 0x220806);

    let mut cx = x0;
    for ch in text.chars() {
        let rows = glyph(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            let row_color = if ry < 3 {
                blend_u8(top_color, mid_color, (ry as u32 * 255) / 3)
            } else {
                blend_u8(mid_color, bot_color, ((ry - 3) as u32 * 255) / 4)
            };
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        let py = y + (ry * scale + sy) as i32;
                        if py < 0 || py >= h as i32 {
                            continue;
                        }
                        for sx in 0..scale {
                            let px = cx + (rx * scale + sx) as i32;
                            if px >= 0 && px < w as i32 {
                                fb[py as usize * w + px as usize] = row_color;
                            }
                        }
                    }
                }
            }
        }
        cx += (6 * scale) as i32;
    }
}
