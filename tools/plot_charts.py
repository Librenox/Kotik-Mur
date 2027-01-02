#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Строит SVG-графики loss/val_loss и tok/s из JSONL-лога обучения (без внешних зависимостей).
Пример: python3 tools/plot_charts.py --log /path/train.jsonl --out-dir docs/assets
"""
import argparse, json, os

def read_log(path):
    rows = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('{'): continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if 'step' in d:
                rows.append(d)
    return rows

def smooth(vals, k):
    out, s = [], 0.0
    for i, v in enumerate(vals):
        s += v
        if i >= k: s -= vals[i - k]
        out.append(s / min(i + 1, k))
    return out

def svg_plot(path, title, series, width=900, height=360, xlabel='шаг', ylabel=''):
    pad_l, pad_r, pad_t, pad_b = 70, 20, 40, 50
    W, H = width - pad_l - pad_r, height - pad_t - pad_b
    all_x = [x for s in series for x, _ in s['pts']]
    all_y = [y for s in series for _, y in s['pts'] if y == y]
    if not all_x or not all_y:
        open(path, 'w', encoding='utf-8').write('<svg xmlns="http://www.w3.org/2000/svg"/>'); return
    x0, x1 = min(all_x), max(all_x); y0, y1 = min(all_y), max(all_y)
    if x1 == x0: x1 = x0 + 1
    if y1 == y0: y1 = y0 + 1
    dy = (y1 - y0) * 0.06; y0 -= dy; y1 += dy
    def X(x): return pad_l + (x - x0) / (x1 - x0) * W
    def Y(y): return pad_t + (1 - (y - y0) / (y1 - y0)) * H
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="DejaVu Sans, Arial, sans-serif">',
         f'<rect width="100%" height="100%" fill="#ffffff"/>',
         f'<text x="{width/2}" y="24" text-anchor="middle" font-size="16" font-weight="bold" fill="#1f2937">{title}</text>']
    for i in range(6):
        gy = y0 + (y1 - y0) * i / 5
        yy = Y(gy)
        p.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+W}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        p.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{gy:.4g}</text>')
    for i in range(6):
        gx = x0 + (x1 - x0) * i / 5
        xx = X(gx)
        p.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t+H}" stroke="#f3f4f6"/>')
        p.append(f'<text x="{xx:.1f}" y="{pad_t+H+18}" text-anchor="middle" font-size="11" fill="#4b5563">{int(gx)}</text>')
    p.append(f'<text x="{pad_l+W/2}" y="{height-8}" text-anchor="middle" font-size="12" fill="#374151">{xlabel}</text>')
    p.append(f'<text x="16" y="{pad_t+H/2}" font-size="12" fill="#374151" transform="rotate(-90 16 {pad_t+H/2})" text-anchor="middle">{ylabel}</text>')
    for s in series:
        pts = s['pts']
        if s.get('dots'):
            for x, y in pts:
                p.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{s["color"]}"/>')
        else:
            poly = ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in pts)
            p.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s.get("width",2)}" points="{poly}"/>')
    lx = pad_l + 10
    for s in series:
        p.append(f'<rect x="{lx}" y="{pad_t+8}" width="12" height="4" fill="{s["color"]}"/>')
        p.append(f'<text x="{lx+16}" y="{pad_t+13}" font-size="12" fill="#374151">{s["name"]}</text>')
        lx += 22 + 8 * len(s['name'])
    p.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(p))
    print('wrote', path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='train.log')
    ap.add_argument('--out-dir', default='docs/assets')
    ap.add_argument('--smooth', type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = read_log(a.log)
    if not rows:
        print('no data'); return
    lrows = [r for r in rows if isinstance(r.get('loss'), (int, float))]
    steps = [r['step'] for r in lrows]
    losses = [r['loss'] for r in lrows]
    sm = smooth(losses, a.smooth)
    series = [{'name': 'loss (сглаж.)', 'color': '#2563eb', 'pts': list(zip(steps, sm))}]
    vpts = [(r['step'], r['val_loss']) for r in rows if isinstance(r.get('val_loss'), (int, float))]
    if vpts:
        series.append({'name': 'val_loss', 'color': '#dc2626', 'pts': vpts, 'dots': True})
    svg_plot(os.path.join(a.out_dir, 'loss_curve.svg'), 'Котик Мур-1B — loss обучения', series, ylabel='loss')
    tpts = []
    for r in rows:
        ts = r.get('tok_s')
        if isinstance(ts, (int, float)) and ts > 0:
            tpts.append((r['step'], ts))
    if tpts:
        smt = smooth([v for _, v in tpts], 100)
        svg_plot(os.path.join(a.out_dir, 'tok_s.svg'), 'Котик Мур-1B — скорость обучения', [
            {'name': 'ток/с (сглаж.)', 'color': '#059669', 'pts': [(x, y) for (x, _), y in zip(tpts, smt)]}],
            ylabel='ток/с')
    print('rows', len(rows), 'step', steps[-1])

if __name__ == '__main__':
    main()
