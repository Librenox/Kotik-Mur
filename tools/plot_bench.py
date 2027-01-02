#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Строит SVG-столбчатые диаграммы скорости из benchmarks/benchmarks.json (без зависимостей)."""
import argparse, json, os

def bar_svg(path, title, items, color='#2563eb'):
    width, height = 900, 380
    pad_l, pad_r, pad_t, pad_b = 70, 20, 50, 110
    W, H = width - pad_l - pad_r, height - pad_t - pad_b
    mx = max((v for _, v in items), default=1) or 1
    n = max(1, len(items)); bw = W / n * 0.62
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="DejaVu Sans, Arial, sans-serif">',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         f'<text x="{width/2}" y="26" text-anchor="middle" font-size="16" font-weight="bold" fill="#1f2937">{title}</text>']
    for i in range(6):
        gy = mx * i / 5; yy = pad_t + H * (1 - i / 5)
        p.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+W}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        p.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{gy:.4g}</text>')
    for i, (label, v) in enumerate(items):
        cx = pad_l + W * (i + 0.5) / n
        bh = H * v / mx
        p.append(f'<rect x="{cx-bw/2:.1f}" y="{pad_t+H-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
        p.append(f'<text x="{cx:.1f}" y="{pad_t+H-bh-6:.1f}" text-anchor="middle" font-size="12" fill="#111827">{v:g}</text>')
        parts = label.split(' — ')
        for j, part in enumerate(parts):
            p.append(f'<text x="{cx:.1f}" y="{pad_t+H+16+j*14:.1f}" text-anchor="middle" font-size="11" fill="#374151">{part}</text>')
    p.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(p))
    print('wrote', path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default='benchmarks/benchmarks.json')
    ap.add_argument('--out-dir', default='docs/assets')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    data = json.load(open(a.json, encoding='utf-8'))
    for kind, title, color, fn in [('generate', 'Скорость генерации (ток/с)', '#2563eb', 'speed.svg'),
                                   ('train', 'Скорость обучения (ток/с, лог-шкала)', '#059669', 'train_speed.svg')]:
        items = [(f"{d['model']} — {d['device']}", d['tok_s']) for d in data if d.get('kind') == kind]
        if kind == 'train':
            # для наглядности показываем значения как есть (масштаб линейный)
            pass
        if items:
            bar_svg(os.path.join(a.out_dir, fn), title, items, color)

if __name__ == '__main__':
    main()
