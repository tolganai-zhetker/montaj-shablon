#!/usr/bin/env python3
"""Телефоннан монтаж: паузаларды кесу, субтитр, жазу, вставка, озвучка.

  montaj.py check
  montaj.py prep  ВИДЕО [--text МӘТІН.txt] [--lang kk] [--pause 0.6] [--keep-pauses]
  montaj.py voice АТЫ --audio ДАУЫС --clips A.mp4 B.mp4 ... [--text МӘТІН.txt]
  montaj.py cut   АТЫ              кесу.json өзгергеннен кейін қайта кесу
  montaj.py board АТЫ              раскадровка -> Раскадровка/
  montaj.py render АТЫ [--draft]   дайын видео -> Дайын/
  montaj.py cover АТЫ              мұқаба
  montaj.py cutout ВИДЕО [--clear] адамды фоннан қию
  montaj.py join ШЫҒЫС А Б ...     видеоларды біріктіру

Жұмыс файлдары: .montaj/АТЫ/  (сөздер.json, кесу.json, жоспар.json, base.mp4)
жоспар.json ішіндегі уақыт — кесілгеннен КЕЙІНГІ видеоның секунды.
"""
import argparse, difflib, json, os, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONTS = Path(__file__).resolve().parent / 'шрифт'
W, H, FPS = 1080, 1920, 30
# Инстаграм батырмалары: жоғары 8 %, төмен 20 %, оң жақ 15 %. Ортадағы жазу екі жағынан бірдей 165 px.
SAFE = (165, 154, 915, 1536)
VIDEO = {'.mp4', '.mov', '.m4v'}
STYLE_DIR = ROOT / 'Стильдер'                           # әр стиль — бөлек папка: стиль.json + паспорт.md + үлгілер
STYLES = {'жай': {'font': 'Montserrat.ttf', 'wght': 700, 'size': 58, 'color': '#FFFFFF', 'accent': '#FFFFFF', 'plate': None}}   # стиль таңдалмаса
STYLES |= {f.parent.name: json.loads(f.read_text('utf-8')) for f in sorted(STYLE_DIR.glob('*/стиль.json'))}


IMG = {'.jpg', '.jpeg', '.png', '.webp', '.heic', '.heif'}
try:                                                     # айфонның HEIC суреттері
    import pillow_heif; pillow_heif.register_heif_opener()
except ImportError: pass


def run(cmd, **k):
    r = subprocess.run([str(c) for c in cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, **k)
    if r.returncode:
        sys.exit('Қате: %s\n%s' % (cmd[0], r.stderr[-1500:]))
    return r


def load(p, d=None):
    return json.loads(Path(p).read_text('utf-8')) if Path(p).exists() else d


def save(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=1), 'utf-8')


def work(name):
    d = ROOT / '.montaj' / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def probe(f):
    j = json.loads(run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', f]).stdout)
    v = next((s for s in j['streams'] if s['codec_type'] == 'video'), None)
    return {'dur': float(j['format']['duration']), 'audio': any(s['codec_type'] == 'audio' for s in j['streams']),
            'hdr': bool(v) and v.get('color_transfer') in ('arib-std-b67', 'smpte2084')}


# ---------- сөздер ----------
def transcribe(wav, d, lang):
    cli = os.environ.get('MONTAJ_WHISPER_CLI')          # компьютердегі сынақ үшін
    if cli:
        run([cli, '-m', os.environ['MONTAJ_WHISPER_MODEL'], '-l', lang, '-f', wav, '-ml', '1', '-sow', '-oj', '-of', d / 'asr', '-np'])
        raw = json.loads((d / 'asr.json').read_text('utf-8', errors='replace'))['transcription']
        w = [{'w': s['text'].strip(), 's': s['offsets']['from'] / 1000, 'e': s['offsets']['to'] / 1000} for s in raw]
    else:
        from faster_whisper import WhisperModel
        m = WhisperModel(os.environ.get('MONTAJ_MODEL', 'medium'), device='cpu', compute_type='int8')
        segs, _ = m.transcribe(str(wav), language=lang, word_timestamps=True, condition_on_previous_text=False)
        w = [{'w': x.word.strip(), 's': x.start, 'e': x.end} for s in segs for x in s.words]
    return [x for x in w if re.search(r'\w', x['w'])]


def norm(t):
    t = re.sub(r'[^\w]', '', t.lower())
    return t.translate(str.maketrans('әғқңөұүһі', 'агкноуухи'))


def align(asr, text):
    """Оқушының өз мәтінін дауыстағы уақытқа отырғызу. *сөз* = маңызды."""
    toks, acc = [], False
    for t in text.split():
        if t.startswith('*'):
            acc = True
        clean = t.replace('*', '')
        if re.search(r'\w', clean):
            toks.append({'w': clean, 'a': acc})
        elif toks:
            toks[-1]['w'] += ' ' + clean
        if t.rstrip('.,!?:;…»"').endswith('*'):
            acc = False
    a, b = [norm(x['w']) for x in asr], [norm(x['w']) for x in toks]
    n, m = len(a), len(b)
    # Динамикалық теңестіру: қазақша тану қателеседі, сондықтан сөздің ұқсастығы бағаланады.
    gap, S = -0.35, [[0.0] * (m + 1) for _ in range(n + 1)]
    sim = [[difflib.SequenceMatcher(None, x, y).ratio() for y in b] for x in a]
    for i in range(1, n + 1): S[i][0] = i * gap
    for j in range(1, m + 1): S[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            S[i][j] = max(S[i-1][j-1] + sim[i-1][j-1] - 0.35, S[i-1][j] + gap, S[i][j-1] + gap)
    i, j, good = n, m, 0
    while i and j:
        if abs(S[i][j] - (S[i-1][j-1] + sim[i-1][j-1] - 0.35)) < 1e-9:
            if sim[i-1][j-1] >= 0.5:
                toks[j-1].update(s=asr[i-1]['s'], e=asr[i-1]['e']); good += 1
            i, j = i - 1, j - 1
        elif abs(S[i][j] - (S[i-1][j] + gap)) < 1e-9: i -= 1
        else: j -= 1
    end = asr[-1]['e'] if asr else 0
    k = 0
    while k < m:                                        # табылмаған сөздер — көршілерінің арасына
        if 's' in toks[k]: k += 1; continue
        q = k
        while q < m and 's' not in toks[q]: q += 1
        s = toks[k-1]['e'] if k else (asr[0]['s'] if asr else 0)
        e = max(toks[q]['s'] if q < m else end, s + 0.05 * (q - k))
        for r in range(k, q):
            toks[r].update(s=s + (e - s) * (r - k) / (q - k), e=s + (e - s) * (r - k + 1) / (q - k))
        k = q
    return toks, good / max(1, m)


# ---------- кесу ----------
def silences(wav, dur, min_len):
    r = run(['ffmpeg', '-nostdin', '-i', wav, '-af', 'volumedetect', '-f', 'null', '-'])
    mean = float(re.search(r'mean_volume: (-?[\d.]+)', r.stderr).group(1))
    r = run(['ffmpeg', '-nostdin', '-i', wav, '-af', 'silencedetect=noise=%.1fdB:d=%.2f' % (mean - 14, min_len), '-f', 'null', '-'])
    s = [float(x) for x in re.findall(r'silence_start: (-?[\d.]+)', r.stderr)]
    e = [float(x) for x in re.findall(r'silence_end: (-?[\d.]+)', r.stderr)] + [dur]
    return list(zip([max(0, x) for x in s], e))


def keeps(dur, cuts):
    out, t = [], 0.0
    for s, e in sorted(cuts):
        if s > t + 0.05: out.append((t, s))
        t = max(t, e)
    if dur > t + 0.05: out.append((t, dur))
    return [(round(s * FPS) / FPS, round(e * FPS) / FPS) for s, e in out]


def to_out(t, kp):
    o = 0.0
    for s, e in kp:
        if t < s: return o
        if t <= e: return o + t - s
        o += e - s
    return o


def vf(info):
    hdr = ('zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,'
           'zscale=t=bt709:m=bt709:r=tv,') if info['hdr'] else ''
    return hdr + 'scale=%d:%d:force_original_aspect_ratio=increase:flags=lanczos,crop=%d:%d,setsar=1,fps=%d,format=yuv420p' % (W, H, W, H, FPS)


ENC = ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p',
       '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']


def do_cut(name):
    d = work(name)
    m = load(d / 'сөздер.json')
    src, info = Path(m['src']), probe(m['src'])
    cuts = load(d / 'кесу.json')
    kp = keeps(info['dur'], [c[:2] for c in cuts])
    if not kp: sys.exit('Бәрі кесіліп кетті: кесу.json тексер.')
    n = len(kp)
    f = ['[0:v]%s,split=%d%s' % (vf(info), n, ''.join('[p%d]' % i for i in range(n)))]
    f.append('[0:a]aresample=48000,asplit=%d%s' % (n, ''.join('[q%d]' % i for i in range(n))))
    for i, (s, e) in enumerate(kp):
        L = e - s
        f.append('[p%d]trim=%.4f:%.4f,setpts=PTS-STARTPTS[v%d]' % (i, s, e, i))
        f.append('[q%d]atrim=%.4f:%.4f,asetpts=PTS-STARTPTS,afade=t=in:d=0.012,afade=t=out:st=%.4f:d=0.012[a%d]' % (i, s, e, max(0, L - 0.012), i))
    sp = m.get('speed', 1)
    f.append(''.join('[v%d][a%d]' % (i, i) for i in range(n)) + 'concat=n=%d:v=1:a=1[v0x][a0x]' % n)
    f.append('[v0x]setpts=PTS/%s,fps=%d[v];[a0x]atempo=%s[a]' % (sp, FPS, sp))
    mute = [] if info['audio'] else ['-f', 'lavfi', '-t', '%.3f' % info['dur'], '-i', 'anullsrc=r=48000:cl=stereo']
    if mute: f = [x.replace('[0:a]', '[1:a]') for x in f]
    run(['ffmpeg', '-nostdin', '-y', '-i', src, *mute, '-filter_complex', ';'.join(f), '-map', '[v]', '-map', '[a]',
         *ENC, '-c:a', 'pcm_s16le', d / 'base.mov'])
    words = []
    for w in m['words']:
        mid = (w['s'] + w['e']) / 2
        # Паузаға түскен сөз жоғалмайды; тек әдейі алынған бөліктің ("алу") сөздері кетеді.
        if not any(c[0] <= mid <= c[1] and (c + ['алу'])[2] != 'пауза' for c in cuts):
            s, e = to_out(w['s'], kp) / sp, to_out(w['e'], kp) / sp
            words.append(dict(w, s=round(s, 3), e=round(max(e, s + 0.06), 3)))
    make_plan(name, words, sum(e - s for s, e in kp) / sp)
    print('Кесілді: %.1f с -> %.1f с, бөлік: %d' % (info['dur'], sum(e - s for s, e in kp) / sp, n))


def make_plan(name, words, dur):
    """Субтитр фразалары: 4 сөзге дейін, сөйлем соңында немесе паузада бөлінеді."""
    d = work(name)
    old = load(d / 'жоспар.json', {})
    subs, cur = [], []
    def flush():
        if cur:
            subs.append({'s': cur[0]['s'], 'e': cur[-1]['e'], 'w': [round(x['s'], 2) for x in cur], 'text': ' '.join(('*%s*' % w['w']) if w.get('a') else w['w'] for w in cur)})
            cur.clear()
    for i, w in enumerate(words):
        if cur and (w['s'] - cur[-1]['e'] > 0.5 or len(cur) >= 4 or len(' '.join(x['w'] for x in cur) + w['w']) > 22): flush()
        cur.append(w)
        if re.search(r'[.!?…]$', w['w']): flush()
    flush()
    for a, b in zip(subs, subs[1:]):
        a['e'] = round(b['s'] if b['s'] - a['e'] < 0.5 else a['e'] + 0.2, 3)
    if old: save(d / 'жоспар.алдыңғы.json', old)
    save(d / 'жоспар.json', {**old, 'style': old.get('style', 'жай'), 'dur': round(dur, 3), 'sub_y': old.get('sub_y', 1400),
                             'subs': subs, 'items': old.get('items', []), 'music': old.get('music')})
    if old.get('items'): print('НАЗАР: кесу өзгерді, items уақытын қайта тексер.')


# ---------- сурет ----------
def font_file(style, name):
    """Шрифт алдымен стильдің өз папкасынан, сосын ортақ папкадан ізделеді. Кез келген .ttf/.otf жарайды."""
    from PIL import ImageFont
    f = next((q for q in (STYLE_DIR / FROM.get(style, style) / name, FONTS / name) if q.exists()), None)
    if not f: sys.exit('Шрифт табылмады: %s' % name)
    if f not in CHECKED:
        t = ImageFont.truetype(str(f), 60)
        none = bytes(t.getmask('\U0010FFFE'))
        bad = [c for c in 'әғқңөұүһіӘҒҚҢӨҰҮҺІ' if bytes(t.getmask(c)) == none or not t.getmask(c).getbbox()]
        if bad: print('НАЗАР: %s шрифтінде жоқ әріптер: %s' % (name, ' '.join(bad)))
        CHECKED.add(f)
    return str(f)


CHECKED, FROM = set(), {}


def font(style, size, accent=False, tag=False):
    from PIL import ImageFont
    st = STYLES[style]
    name = (st.get('tag_font') if tag else st.get('accent_font') if accent else None) or st['font']
    f = ImageFont.truetype(font_file(style, name), int(size))
    wg = (st.get('accent_wght') if accent else None) or st.get('wght')
    if wg:
        try:
            f.set_variation_by_axes([wg if b'eight' in (a['name'] or b'') else a['default'] for a in f.get_variation_axes()])
        except OSError: pass
    return f


def parse(text, join=False):
    if join:                                            # қатар тұрған маңызды сөздер — бір плашка
        out = []
        for w, a in parse(text):
            if a and out and out[-1][1]: out[-1] = (out[-1][0] + ' ' + w, True)
            else: out.append((w, a))
        return out
    out, acc = [], False
    for t in text.split():
        if t.startswith('*'): acc = True
        out.append((t.replace('*', ''), acc))
        if t.rstrip('.,!?:;…»"').endswith('*'): acc = False
    return out


LIGHT = []                                              # ашық бет тұрған уақыт: ол жерде көлеңке керек емес


def text_image(text, style, size=None, max_w=SAFE[2] - SAFE[0], color=None, shadow=True, only=None):
    """Мәтін блогы. *сөз* — маңызды, | — жаңа жол, жол басындағы # — кішкентай түсті бирка."""
    from PIL import Image, ImageDraw, ImageFilter
    st = STYLES[style]
    size = size or st['size']
    if st.get('lower'): text = text.lower()
    tr, atr = st.get('tracking', 0), st.get('accent_tracking', 0)      # әріп арасы, size бөлігімен
    length = lambda f, t, k, z: sum(f.getlength(c) + z * k for c in t) - z * k if k else f.getlength(t)
    def draw(d, x, y, t, f, k, z, fill):
        if not k: d.text((x, y), t, font=f, fill=fill, anchor='ls'); return
        for c in t: d.text((x, y), c, font=f, fill=fill, anchor='ls'); x += f.getlength(c) + z * k
    while True:
        fn, fa, ft = font(style, size), font(style, size, True), font(style, size * 0.5, tag=True)
        sp, lines = size * st.get('space', 0.25), []
        for part in text.split('|'):
            part = part.strip()
            if part.startswith('#'): lines.append(('#', part[1:].strip(), length(ft, part[1:].strip(), 0, 0) + size * 0.32)); continue
            cur, cw = [], 0
            for w, a in parse(part, bool(st['plate'])):
                l = length(fa if a else fn, w, atr if a else tr, size) + (size * 0.24 if a and st['plate'] else 0)
                if cur and cw + sp + l > max_w: lines.append(('t', cur, cw)); cur, cw = [], 0
                cw += (sp if cur else 0) + l; cur.append((w, a, l))
            if cur: lines.append(('t', cur, cw))
        if not lines: sys.exit('Бос мәтін: %r' % text)
        if max(l[2] for l in lines) <= max_w or size < 24: break
        size -= 2
    lh, pad = int(size * st.get('leading', 1.16)), 40
    w = int(max(l[2] for l in lines)) + 2 * pad
    hs = [int(size * 0.74) if l[0] == '#' else lh for l in lines]
    im = Image.new('RGBA', (w, sum(hs) + int(size * 0.3) + 2 * pad), (0, 0, 0, 0))
    sh = Image.new('L', im.size, 0)
    d, ds, top, n = ImageDraw.Draw(im), ImageDraw.Draw(sh), pad, -1
    for (kind, ln, cw), h in zip(lines, hs):
        x, base = (w - cw) / 2, top + int(size * 0.80)
        if kind == '#':
            n += 1; y0 = top + size * 0.10
            if only is not None and n != only: top += h; continue
            d.rectangle([x, y0, x + cw, y0 + size * 0.68], fill=st.get('tag', st['accent']))
            d.text((x + cw / 2, y0 + size * 0.34), ln, font=ft, fill='#FFFFFF', anchor='mm')
        else:
            for t, a, l in ln:
                f, k = (fa, atr) if a else (fn, tr); n += 1
                if only is not None and n != only: pass
                elif a and st['plate']:
                    d.rounded_rectangle([x, base - size * 0.70, x + l, base + size * 0.23], st.get('radius', 0), fill=st['plate'])
                    draw(d, x + size * 0.12, base, t, f, k, size, st['accent'])
                else:
                    draw(ds, x, base, t, f, k, size, 150)
                    draw(d, x, base, t, f, k, size, st['accent'] if a else (color or st['color']))
                x += l + sp
        top += h
    dark = color and sum(int(color[i:i + 2], 16) for i in (1, 3, 5)) < 240
    if not shadow or dark: return im, pad
    shade = Image.new('RGBA', im.size, (0, 0, 0, 255)); shade.putalpha(sh.filter(ImageFilter.GaussianBlur(9)))
    return Image.alpha_composite(shade, im), pad


def variant(it, st):
    """Бір жазуға ғана басқа шрифт, түс: item ішінде font, wght, accent, accent_font, plate, tracking, leading, lower жазуға болады."""
    keys = ('font', 'wght', 'accent', 'accent_font', 'accent_wght', 'accent_tracking', 'plate', 'tracking', 'leading', 'space', 'lower', 'radius', 'tag')
    own = {k: it[k] for k in keys if k in it}
    if not own: return it.get('style', st)
    key = '_%d' % len(STYLES); STYLES[key] = dict(STYLES[it.get('style', st)], **own); FROM[key] = it.get('style', st)
    return key


def pill(im, pad, color, r=18, mx=26, my=8):
    """Жазудың артына түсті плашка."""
    from PIL import Image, ImageDraw
    b = im.getbbox(); m = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(m).rounded_rectangle([pad - mx, pad - my, im.width - pad + mx, im.height - pad + my], r, fill=color)
    b = im.getbbox(); o = Image.new('RGBA', im.size, (0, 0, 0, 0)); o.paste(im, (0, int(im.height / 2 - (b[1] + b[3]) / 2)))   # мәтін дәл ортада
    return Image.alpha_composite(m, o)


def shadowed(im, blur=16, dy=12, op=90):
    """Карточкаға жұмсақ көлеңке; шеті 50 px кеңейеді."""
    from PIL import Image, ImageFilter
    o = Image.new('RGBA', (im.width + 100, im.height + 100), (0, 0, 0, 0)); a = Image.new('L', o.size, 0)
    a.paste(im.getchannel('A').point(lambda v: v * op // 255), (50, 50 + dy))
    o.putalpha(a.filter(ImageFilter.GaussianBlur(blur))); o.alpha_composite(im, (50, 50))
    return o


def thumb(f, w, h):
    from PIL import Image, ImageOps
    q = ROOT / f
    if not q.exists(): sys.exit('Файл жоқ: %s' % f)
    if q.suffix.lower() in VIDEO:
        b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', '0.5', '-i', str(q), '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'png', '-'], capture_output=True).stdout
        import io
        im = Image.open(io.BytesIO(b))
    else: im = ImageOps.exif_transpose(Image.open(q))
    return ImageOps.fit(im.convert('RGB'), (w, h), Image.LANCZOS)


def grid(files):
    """Рилстер торы (инстаграм бетіндей), 3 қатар, биік сурет."""
    from PIL import Image
    w, h, g = 354, 500, 9; n = max(24, len(files)); rows = (n + 2) // 3
    o = Image.new('RGB', (W, rows * (h + g)), '#101010'); th = [thumb(f, w, h) for f in files]
    for i in range(rows * 3): o.paste(th[(i + i // 3) % len(th)], (i % 3 * (w + g), i // 3 * (h + g)))
    return o


def film(it):
    """Кинотаспа: рилстер бірінің артынан бірі жылжиды."""
    from PIL import Image, ImageDraw
    h = it.get('h', 420); w = int(h * 9 / 16); g = 22; bar = 54; fs = it['files']; n = max(12, len(fs) * 2)
    o = Image.new('RGBA', (n * (w + g) + g, h + 2 * bar), it.get('color', '#16090D')); d = ImageDraw.Draw(o); th = [thumb(f, w, h) for f in fs]
    for i in range(n): o.paste(th[i % len(th)], (g + i * (w + g), bar))
    for x in range(12, o.width, 46):
        for y in (14, h + bar + 14): d.rounded_rectangle([x, y, x + 26, y + 26], 6, fill='#FFFFFF')
    v, ang, per = it.get('speed', 60), it.get('rot', -5), len(fs) * (w + g)
    import math
    c, z = math.cos(math.radians(ang)), math.sin(math.radians(ang)); full = o.rotate(ang, Image.BICUBIC, expand=True)      # бір рет бұрылады, сосын тек жылжиды
    hh = int(o.height * c + W * abs(z)) + 4
    def fn(t):
        x = v * t % per + 80 + W / 2 - o.width / 2                                                                  # таспа бойымен
        cx, cy = full.width / 2 + x * c, full.height / 2 - x * z
        return full.crop((int(cx - W / 2), int(cy - hh / 2), int(cx - W / 2) + W, int(cy - hh / 2) + hh))
    return dict(s=it['s'], e=it['e'], x=0, y=int(it.get('y', 800) - hh / 2), fn=fn, box=None, what='таспа', z=1)


def card(it, st):
    """Ақ карточка: тақырып, қатарлар бір-бірлеп шығады, соңында қорытынды."""
    from PIL import Image, ImageDraw
    w, rows, col = it.get('w', 700), it.get('rows', []), it.get('color', STYLES[st].get('tag', '#8E0B2A'))
    f1, f2, f3 = font(st, 40), font(st, 46, True), font(st, 54, True)
    q = 96; top = 116 if it.get('title') else 40; h = top + q * len(rows) + (150 if it.get('total') else 30); step = it.get('step', 0.5)
    def mk(k, tot):
        c = Image.new('RGBA', (w * 2, h * 2), (0, 0, 0, 0)); ImageDraw.Draw(c).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], 72, fill='#FFFDF9')
        c = c.resize((w, h), Image.LANCZOS); d = ImageDraw.Draw(c)
        if it.get('title'): d.text((w / 2, 66), it['title'], font=f3, fill=col, anchor='mm')
        for i, (a, b) in enumerate(rows[:k]):
            y = top + q * i + q / 2; d.text((54, y), a, font=f1, fill='#1D1D1F', anchor='lm'); d.text((w - 54, y), b, font=f2, fill=col, anchor='rm')
            if i: d.line([54, y - q / 2, w - 54, y - q / 2], fill='#E6DDD6', width=2)
        if tot:
            y = top + q * len(rows); d.line([54, y, w - 54, y], fill=col, width=3); d.text((w / 2, y + 76), it['total'], font=f3, fill=col, anchor='mm')
        c = shadowed(c); return c.rotate(it['rot'], Image.BICUBIC, expand=True) if it.get('rot') else c
    S = {}
    def fn(t):
        k = min(len(rows), int(max(0, t - 0.4) / step) + 1); tot = bool(it.get('total')) and t > 0.4 + step * len(rows)
        if (k, tot) not in S: S[k, tot] = mk(k, tot)
        return S[k, tot]
    a = fn(0); x, y = int(it.get('x', W / 2) - a.width / 2), int(it.get('y', 760) - a.height / 2)
    return dict(s=it['s'], e=it['e'], x=x, y=y, fn=fn, box=(x + 50, y + 50, x + a.width - 50, y + a.height - 50), what='карточка', z=1)


def bubbles(it, st):
    """Пікірлер: хабарлама карточкалары бір-бірлеп."""
    from PIL import Image, ImageDraw
    f, w, out, y = font(st, 34), it.get('w', 620), [], it.get('y', 260)
    for i, tx in enumerate(it['texts']):
        ls = tx.split('|'); h = 40 + 44 * len(ls); c = Image.new('RGBA', (w * 2, h * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(c)
        d.rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], 48, fill=it.get('color', '#3A2430'), outline='#FFFFFF66', width=3)
        d.ellipse([36, h - 58, 152, h + 58], fill=['#B3203F', '#C69A55', '#3F7A6C'][i % 3]); c = c.resize((w, h), Image.LANCZOS); d = ImageDraw.Draw(c)
        for j, l in enumerate(ls): d.text((98, h / 2 + (j - (len(ls) - 1) / 2) * 44), l, font=f, fill='#FFFFFF', anchor='lm')
        x = int(it.get('x', W / 2) - w / 2 + (-14, 14)[i % 2]); a = it['s'] + i * it.get('step', 0.5)
        out.append(dict(s=a, e=it['e'], x=x, y=y, img=c, box=(x, y, x + w, y + h), what='пікір', z=2)); y += h + 16
    return out


def typing(it, st):
    """Теріліп жатқан хабарлама: ақ панель, өріс және қазақша пернетақта."""
    from PIL import Image, ImageDraw
    w = it.get('w', 520); k = w / 520; h = int(430 * k); col = it.get('color', STYLES[st].get('tag', '#8E0B2A')); Z = 2
    ft, fk, fi = font(st, 27 * k * Z, True), font(st, 23 * k * Z), font(st, 34 * k * Z)
    b = Image.new('RGBA', (w * Z, h * Z), (0, 0, 0, 0)); d = ImageDraw.Draw(b); u = k * Z
    d.rounded_rectangle([0, 0, w * Z - 1, h * Z - 1], 40 * u, fill='#FBF7F4'); d.rounded_rectangle([225 * u, 14 * u, 295 * u, 20 * u], 3 * u, fill='#CFC6C0')
    d.text((260 * u, 48 * u), it.get('title', 'Пікірлер'), font=ft, fill='#1D1D1F', anchor='mm')
    d.rounded_rectangle([24 * u, 78 * u, 496 * u, 142 * u], 32 * u, fill='#F1E9DD'); d.ellipse([436 * u, 84 * u, 488 * u, 136 * u], fill=col)
    d.line([462 * u, 124 * u, 462 * u, 98 * u], fill='white', width=int(4 * u)); d.line([452 * u, 108 * u, 462 * u, 97 * u, 472 * u, 108 * u], fill='white', width=int(4 * u))
    for j, row in enumerate(('әіңғүұқөһ', 'йцукенгшщзх', 'фывапролджэ', 'ячсмитьбю')):
        kw = 40; x0 = 260 - len(row) * (kw + 4) / 2
        for i, c in enumerate(row):
            x, y = x0 + i * (kw + 4), 160 + j * 56; d.rounded_rectangle([x * u, y * u, (x + kw) * u, (y + 46) * u], 8 * u, fill='#FFFFFF', outline='#E2D9D2', width=2)
            d.text(((x + kw / 2) * u, (y + 23) * u), c, font=fk, fill='#1D1D1F', anchor='mm')
    C, tx = {}, it['text']
    def fn(t):
        n = min(len(tx), int(max(0, t - 0.5) * it.get('cps', 11))); cur = int(t * 2) % 2
        if (n, cur) not in C:
            c = b.copy(); e = ImageDraw.Draw(c); e.text((46 * u, 110 * u), tx[:n], font=fi, fill='#1D1D1F', anchor='lm')
            if cur: x = 46 * u + fi.getlength(tx[:n]) + 4 * u; e.line([x, 92 * u, x, 128 * u], fill=col, width=int(3 * u))
            C[n, cur] = c.resize((w, h), Image.LANCZOS)
        return C[n, cur]
    x, y = int(it.get('x', W / 2) - w / 2), int(it.get('y', 1200) - h / 2)
    return dict(s=it['s'], e=it['e'], x=x, y=y, fn=fn, box=None, what='теру', z=1.5)


def outline(fr, l, t, a):
    """Адамның айналасына қолмен сызылған сызық: ақырын сызылады, сәл дірілдейді."""
    import cv2, numpy as np
    m = cv2.GaussianBlur(cv2.resize(a[..., 0], (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 2.3); k = min(1, (t - l['s']) / 0.9); al = min(1, (l['e'] - t) / 0.3)
    over = fr.copy(); seed = int(t * 8)
    for off, col, th in ((26, l.get('color2', '#FFF6E6'), 9), (44, l.get('color', '#D3201F'), 7)):
        g = cv2.dilate((m > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (off // 4) + 1,) * 2))
        cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs: continue
        q = max(cs, key=len)[:, 0].astype(np.float32) * 4 + 2; low = l.get('till', 1180)
        ok = (q[:, 1] < low) & (q[:, 0] > 6) & (q[:, 0] < W - 7)                  # тек бас пен иық
        i0 = np.argmax(~ok) if (~ok).any() else 0; q = np.roll(q, -i0, 0); ok = np.roll(ok, -i0); q = q[ok][::4]
        if len(q) < 4: continue
        rng = np.random.default_rng(seed + off); q = q + cv2.GaussianBlur(rng.normal(0, 9, q.shape).astype(np.float32), (1, 5), 0)
        q = q[:max(2, int(len(q) * k))]; c = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
        for u, v in zip(q[:-1], q[1:]):
            if np.hypot(*(u - v)) < 90: cv2.line(over, tuple(int(z) for z in u), tuple(int(z) for z in v), c, th, cv2.LINE_AA)
    fr[:] = (fr * (1 - al) + over * al).astype(np.uint8)


def deco(bg, l, t):
    """Беттің безендіруі: жеңіл тор және баяу қалқыған түсті шарлар."""
    import cv2, numpy as np
    if 'balls' not in l:
        base = np.array([int(l.get('deco_color', '#A3123A')[i:i + 2], 16) for i in (1, 3, 5)], np.float32); l['balls'] = []
        for bx, by, rr, bl in ((60, 330, 120, 10), (1010, 250, 62, 0), (985, 1500, 170, 26), (40, 1180, 66, 3), (1040, 900, 48, 5), (190, 1640, 110, 16)):
            n = rr + bl * 2 + 4; yy, xx = np.mgrid[-n:n, -n:n].astype(np.float32); dd = np.hypot(xx, yy)
            lt = np.clip(1.15 - np.hypot(xx + rr * .35, yy + rr * .4) / (rr * 1.5), 0.25, 1.15)[..., None]; c = np.clip(base * lt + 255 * np.clip(1 - np.hypot(xx + rr * .38, yy + rr * .45) / (rr * .3), 0, 1)[..., None] * .55, 0, 255)
            m = np.clip(rr - dd, 0, 1)
            if bl: m = cv2.GaussianBlur(m, (0, 0), bl)
            l['balls'].append((bx, by, n, c, m[..., None]))
        g = bg.copy(); g[::120] *= .955; g[:, ::120] *= .955; l['paper'] = g
    o = l['paper'].copy()
    for i, (bx, by, n, c, m) in enumerate(l['balls']):
        x, y = int(bx + 14 * np.sin(t * .7 + i)), int(by + 22 * np.sin(t * .55 + i * 1.7)); x0, y0, x1, y1 = max(0, x - n), max(0, y - n), min(W, x + n), min(H, y + n)
        if x1 <= x0 or y1 <= y0: continue
        a = slice(y0 - y + n, y1 - y + n), slice(x0 - x + n, x1 - x + n); o[y0:y1, x0:x1] = o[y0:y1, x0:x1] * (1 - m[a]) + c[a] * m[a]
    return o


def rounded(im, r):
    from PIL import Image, ImageDraw
    m = Image.new('L', (im.width * 2, im.height * 2), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, m.width - 1, m.height - 1], r * 2, fill=255)
    im = im.convert('RGBA'); im.putalpha(m.resize(im.size, Image.LANCZOS))
    return im


class Clip:
    """Видео вставка: керек кадрды ретімен оқиды."""
    def __init__(self, path, w, h, start, dur, loop=False):
        self.w, self.h, self.i, self.last = w, h, -1, None
        info = probe(path)
        f = vf(info).split('scale=')[0] + 'scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,fps=%d,format=rgb24' % (w, h, w, h, FPS)
        if loop: start = start % max(0.1, info['dur'])
        self.p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'quiet', *(['-stream_loop', '-1'] if loop else []), '-ss', str(start), '-t', str(dur + 0.2), '-i', str(path),
                                   '-vf', f, '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)

    def frame(self, i):
        import numpy as np
        while self.i < i:
            b = self.p.stdout.read(self.w * self.h * 3)
            if len(b) < self.w * self.h * 3: break
            self.last = np.frombuffer(b, np.uint8).reshape(self.h, self.w, 3); self.i += 1
        if self.last is None: sys.exit('Вставка оқылмады')
        return self.last


def wall(it, style):
    """Қабырғадағы жазу: мәтін 4 бұрышқа перспективамен жатады, қабырғаның фактурасы көрініп тұрады.
    corners: [сол-жоғары, оң-жоғары, оң-төмен, сол-төмен] пиксельмен (1080x1920). Камера қозғалмауы керек."""
    import cv2, numpy as np
    from PIL import Image
    q = np.float32(it['corners'])
    if q.shape != (4, 2) or not cv2.isContourConvex(q.reshape(-1, 1, 2)): sys.exit('corners қате: 4 нүкте, сағат тілімен')
    im, pad = text_image(it['text'], style, 150, max_w=1400, color=it.get('color'), shadow=False)
    im = im.crop(im.getbbox())
    # Мәтін созылмауы үшін бұрыштардың ішіне өз пропорциясымен, ортаға сыйғызамыз.
    qw = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    qh = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    k = max(im.width / qw, im.height / qh)
    cv = Image.new('RGBA', (int(qw * k) + 1, int(qh * k) + 1), (0, 0, 0, 0))
    cv.alpha_composite(im, ((cv.width - im.width) // 2, (cv.height - im.height) // 2))
    src = np.float32([[0, 0], [cv.width, 0], [cv.width, cv.height], [0, cv.height]])
    a = np.asarray(cv).astype(np.float32); a[..., :3] *= a[..., 3:] / 255
    out = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, q), (W, H), flags=cv2.INTER_AREA)
    al = out[..., 3:]; out[..., :3] = np.where(al > 0, out[..., :3] * 255 / np.maximum(al, 1), 0)
    im = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    b = im.getbbox()
    if not b: sys.exit('Қабырғадағы жазу кадрдан тыс')
    return dict(s=it['s'], e=it['e'], x=b[0], y=b[1], img=im.crop(b), box=b, what='қабырға «%s»' % it['text'], z=0.5, wall=it.get('mode', 'бояу'))


def media_size(path):
    if Path(path).suffix.lower() in VIDEO:
        j = json.loads(run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-of', 'json', path]).stdout)['streams'][0]
        w, h = j['width'], j['height']
        rot = [int(x.get('rotation', 0)) for x in j.get('side_data_list', [])]
        return (h, w) if any(abs(r) in (90, 270) for r in rot) else (w, h)
    from PIL import Image, ImageOps
    return ImageOps.exif_transpose(Image.open(path)).size


def build(plan):
    """Барлық қабат: {s, e, box, img | clip}."""
    from PIL import Image, ImageOps
    L, st = [], plan['style']
    if st not in STYLES: sys.exit('Белгісіз стиль: %s. Бар: %s' % (st, ', '.join(STYLES)))
    lum = lambda c: isinstance(c, str) and c.startswith('#') and sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) > 480
    LIGHT[:] = [(q['s'], q['e']) for q in plan['items'] if q['type'] == 'бет' and lum(q.get('bg', '#FFFFFF'))]
    pages = [(q['s'], q['e'], 0.5) for q in plan['items'] if q['type'] in ('бет', 'стикер')]
    for it in plan['items']:
        if it['type'] not in ('бет', 'стикер'):
            for a, b, g in pages:
                if a <= it['s'] and b - g < it['e'] <= b + 0.1: it = dict(it, e=round(b - g, 3))
        kind = it['type']
        if it['e'] - it['s'] < 0.6: sys.exit('Тым қысқа: %s' % it)
        if kind == 'жазу':
            sh = not any(a <= it['s'] + 0.4 and it['e'] <= b + 0.4 for a, b in LIGHT)
            sty = variant(it, st); size = it.get('size', STYLES[sty]['size']); mw = it.get('w', SAFE[2] - SAFE[0])
            im, pad = text_image(it['text'], sty, size, max_w=mw, color=it.get('color'), shadow=sh)
            x, y = int(it.get('x', W / 2) - im.width / 2), int(it.get('y', 330) - im.height / 2)
            if it.get('step'):                          # сөздер айтылған сайын бір-бірлеп шығады
                tot = sum(1 if q.strip().startswith('#') else len(parse(q, bool(STYLES[sty]['plate']))) for q in it['text'].split('|'))
                for i in range(1, tot):
                    a = min(it['s'] + i * it['step'], it['e'] - 0.6)
                    L.append(dict(s=a, e=it['e'], x=x, y=y, img=text_image(it['text'], sty, size, max_w=mw, color=it.get('color'), shadow=sh, only=i)[0], box=None, what='сөз', z=2, quick=True))
                full, im = im, text_image(it['text'], sty, size, max_w=mw, color=it.get('color'), shadow=sh, only=0)[0]
                if it.get('ghost'):                     # әлі айтылмаған сөздер сұр болып көрініп тұрады
                    gh = full.copy(); gh.putalpha(gh.getchannel('A').point(lambda v: int(v * 0.38))); gh.alpha_composite(im); im = gh
            if it.get('pill'): im = pill(im, pad, it['pill'])
            if it.get('strike'):                        # «бұлай емес» деп сызып тастау
                from PIL import ImageDraw
                ImageDraw.Draw(im).line([pad - 24, im.height * .56, im.width - pad + 24, im.height * .42], fill=it['strike'], width=6)
            if it.get('rot'):
                from PIL import Image as I
                a = im.rotate(it['rot'], I.BICUBIC, expand=True); x -= (a.width - im.width) // 2; y -= (a.height - im.height) // 2; im = a
            if it.get('frame'):                         # редактордағы сияқты белгілеу рамкасы
                from PIL import ImageDraw
                d = ImageDraw.Draw(im); b = [pad - 26, pad - 20, im.width - pad + 25, im.height - pad + 12]
                d.rectangle(b, outline=it['frame'], width=3)
                for hx in (b[0], (b[0] + b[2]) / 2, b[2]):
                    for hy in (b[1], (b[1] + b[3]) / 2, b[3]):
                        if (hx, hy) != ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2): d.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], fill='white', outline=it['frame'], width=3)
            L.append(dict(s=it['s'], e=it['e'], x=x, y=y, img=im, box=(x + pad, y + pad, x + im.width - pad, y + im.height - pad), what='жазу «%s»' % it['text'], z=2))
        elif kind == 'вставка':
            p = ROOT / it['file']
            if not p.exists(): sys.exit('Вставка жоқ: %s' % it['file'])
            full = it.get('mode') == 'толық'
            mw, mh = media_size(p)
            if full: w, h = W, H
            else:
                k = min(it.get('w', 700) / mw, it.get('h', 620) / mh)
                w, h = int(mw * k) // 2 * 2, int(mh * k) // 2 * 2
            x, y = (0, 0) if full else (int(it.get('x', W / 2) - w / 2), int(it.get('y', 470) - h / 2))
            r = dict(s=it['s'], e=it['e'], x=x, y=y, box=None if full else (x, y, x + w, y + h), what='вставка %s' % p.name, z=0 if full else 1)
            if p.suffix.lower() in VIDEO:
                r.update(path=p, w=w, h=h, start=it.get('from', 0), mask=rounded(Image.new('RGB', (w, h)), 0 if full else 32).getchannel('A'))
            else:
                im = ImageOps.fit(ImageOps.exif_transpose(Image.open(p)).convert('RGB'), (w, h), Image.LANCZOS)
                if it.get('border') and not full:
                    from PIL import ImageDraw
                    ImageDraw.Draw(im).rounded_rectangle([0, 0, w - 1, h - 1], 32, outline=it['border'], width=it.get('bw', 12))
                r['img'] = im.convert('RGBA') if full else rounded(im, 32)
            if it.get('border'): r['border'], r['bw'] = it['border'], it.get('bw', 12)
            if it.get('rot') or it.get('shadow'): r['rot'], r['shadow'] = it.get('rot', 0), True
            if it.get('behind'): r['behind'] = True
            L.append(r)
        elif kind == 'шеңбер':                          # түсті дөңгелектегі сан
            from PIL import Image, ImageDraw
            r = it.get('r', 140); im = Image.new('RGBA', (r * 4 + 80, r * 4 + 80), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
            d.ellipse([40, 40, r * 4 + 40, r * 4 + 40], fill=it.get('color', '#A50000'))
            f = font(variant(it, st), r * 2.3, True); b = f.getbbox(it['text']); d.text((r * 2 + 40 - (b[0] + b[2]) / 2, r * 2 + 40 - (b[1] + b[3]) / 2), it['text'], font=f, fill='#FFFFFF')
            im = im.resize((r * 2 + 40, r * 2 + 40), Image.LANCZOS); x, y = int(it['x'] - r - 20), int(it['y'] - r - 20)
            L.append(dict(s=it['s'], e=it['e'], x=x, y=y, img=im, box=(x + 20, y + 20, x + 20 + 2 * r, y + 20 + 2 * r), what='шеңбер %s' % it['text'], z=1, behind=bool(it.get('behind'))))
        elif kind == 'таспа': L.append(film(it))
        elif kind == 'карточка': L.append(card(it, it.get('style', st)))
        elif kind == 'пікірлер': L.extend(bubbles(it, it.get('style', st)))
        elif kind == 'теру': L.append(typing(it, it.get('style', st)))
        elif kind == 'контур': L.append(dict(it, x=0, y=0, box=None, what='контур', z=5, contour=True))
        elif kind == 'зум': L.append(dict(it, x=0, y=0, box=None, what='зум', z=-1.5, base='зум', cx=it.get('x', W / 2), cy=it.get('y', 800)))
        elif kind == 'бұлдыр': L.append(dict(it, bx=it['x'], by=it['y'], x=0, y=0, box=None, what='бұлдыр', z=1.4, blurbox=True))
        elif kind == 'ауада': L.append(air(it, it.get('style', st)))
        elif kind == 'фон' and it.get('bg', 'бұлдыр') == 'бұлдыр': L.append(dict(it, bg='бұлдыр', x=0, y=0, box=None, what='фон', z=-3, base='фон', cx=0, cy=0))
        elif kind in ('бет', 'стикер', 'фон'):
            bg = it.get('bg', '#FFFFFF')
            r = dict(it, x=0, y=0, box=None, what=kind, z=-3 if kind == 'фон' else -2, base=kind, cx=it.get('x', W / 2), cy=it.get('y', 860))
            if isinstance(bg, list): r['tall'] = grid(bg)
            elif not bg.startswith('#'):
                q = ROOT / bg
                if not q.exists(): sys.exit('Фон жоқ: %s' % bg)
                if q.suffix.lower() in VIDEO: r['bgclip'] = q
                else: r['bgimg'] = ImageOps.fit(ImageOps.exif_transpose(Image.open(q)).convert('RGB'), (W, H), Image.LANCZOS)
            L.append(r)
        elif kind == 'артында':                         # үлкен сөз адамның артында тұрады
            from PIL import Image as I
            key = '_артында'
            STYLES[key] = dict(STYLES[it.get('style', st)], lower=False, **{k: it[k] for k in ('font', 'wght', 'tracking', 'leading', 'accent', 'accent_font', 'plate') if k in it})
            FROM[key] = it.get('style', st)
            if STYLES[key].get('upper'): it = dict(it, text=it['text'].upper())
            im, _ = text_image(it['text'], key, 300, max_w=99999, color=it.get('color'), shadow=False)
            im = im.crop(im.getbbox())
            w = it.get('w', 750); h = it.get('h') or int(im.height * w / im.width)
            im = im.resize((w, h), I.LANCZOS)
            x, y = int(it.get('x', W / 2) - w / 2), int(it.get('y', 520) - h / 2)
            L.append(dict(s=it['s'], e=it['e'], x=x, y=y, img=im, box=(x, y, x + w, y + h), what='артында «%s»' % it['text'], z=-1, behind=True))
        elif kind == 'қабырға':
            L.append(dict(wall(it, it.get('style', st)), behind=bool(it.get('person'))))
        else: sys.exit('Белгісіз түр: %s (жазу, вставка, артында, қабырға, шеңбер, бет, стикер, таспа, карточка, пікірлер, теру, контур, фон, зум, бұлдыр, ауада)' % kind)
    sub = '_sub'; STYLES[sub] = dict(STYLES[st], **STYLES[st].get('sub', {})); FROM[sub] = st
    for s in plan['subs'] if plan.get('show_subs', True) else []:
        busy = [q for q in plan['items'] if q['type'] in ('жазу', 'бет', 'стикер', 'карточка', 'таспа') and min(q['e'], s['e']) - max(q['s'], s['s']) > 0.4 * (s['e'] - s['s'])]
        if plan.get('sub_skip'):                         # экранда сол сөз тұрса, субтитр қайталамайды
            if busy: continue
            nx = [q['s'] for q in plan['items'] if q['type'] in ('жазу', 'артында', 'бет', 'стикер') and s['s'] < q['s'] < s['e']]
            pv = [q['e'] for q in plan['items'] if q['type'] in ('жазу', 'бет', 'стикер') and q['s'] <= s['s'] < q['e'] < s['e']]
            s = dict(s, s=max([s['s'], *pv]), e=min([s['e'], *nx]))
            if s['e'] - s['s'] < 0.5: continue
        if plan.get('sub_hl'): L.extend(spoken(s, sub, plan)); continue
        im, pad = text_image(s['text'], sub, max_w=plan.get('sub_w', SAFE[2] - SAFE[0]))
        if STYLES[sub].get('pill'): im = pill(im, pad, STYLES[sub]['pill'], 10, 16, 4)
        x, y = int(plan.get('sub_x', W / 2) - im.width / 2), int(plan['sub_y'] - im.height / 2)
        L.append(dict(s=s['s'], e=s['e'], x=x, y=y, img=im, box=(x + pad, y + pad, x + im.width - pad, y + im.height - pad), what='субтитр «%s»' % s['text'], z=3, sub=True))
    return sorted(L, key=lambda l: l['z'])


def spoken(s, sub, plan):
    """Субтитр: айтылып жатқан сөз түсін өзгертеді."""
    key = '_сөз'; hl = plan['sub_hl'] if isinstance(plan['sub_hl'], str) else '#FFE14D'
    STYLES[key] = dict(STYLES[sub], accent=hl, accent_font=None, accent_wght=None, accent_tracking=STYLES[sub].get('tracking', 0), plate=None); FROM[key] = FROM[sub]
    lines = [q.replace('*', '').split() for q in s['text'].split('|')]; n = sum(map(len, lines)); out = []
    ts = s.get('w') or []
    if len(ts) != n: ts = [s['s'] + (s['e'] - s['s']) * i / n for i in range(n)]
    ts = [s['s'], *ts[1:], s['e']]
    for i in range(n):
        if ts[i + 1] <= ts[i]: continue
        k = -1; rows = []
        for l in lines:
            row = []
            for w in l: k += 1; row.append('*%s*' % w if k == i else w)
            rows.append(' '.join(row))
        im, pad = text_image('|'.join(rows), key, max_w=plan.get('sub_w', SAFE[2] - SAFE[0]))
        if STYLES[sub].get('pill'): im = pill(im, pad, STYLES[sub]['pill'], 10, 16, 4)
        x, y = int(plan.get('sub_x', W / 2) - im.width / 2), int(plan['sub_y'] - im.height / 2)
        out.append(dict(s=ts[i], e=ts[i + 1], x=x, y=y, img=im, box=(x + pad, y + pad, x + im.width - pad, y + im.height - pad), what='субтитр «%s»' % s['text'], z=3, sub=True, inst=i > 0))
    return out


def air(it, style):
    """Ауадағы жазу: қабат дайындалады, орнын air_track есептейді."""
    im, pad = text_image(it['text'], style, it.get('size', 130), max_w=it.get('w', 750), color=it.get('color'))
    x, y = int(it.get('x', W / 2) - im.width / 2), int(it.get('y', 420) - im.height / 2)
    return dict(s=it['s'], e=it['e'], x=0, y=0, air=dict(it), art=im, at=(x, y), box=None, what='ауада «%s»' % it['text'], z=0.6, behind=it.get('person', True),
                abox=(x + pad, y + pad, x + im.width - pad, y + im.height - pad))


def air_track(d, L, matte):
    """Камераның қозғалысын бақылау. Нәтижесі сақталады, екінші рет есептелмейді."""
    import cv2, hashlib, numpy as np
    from PIL import Image
    import aua
    base = d / 'base.mov'
    for l in L:
        if 'air' not in l: continue
        s, e = l['s'], l['e']
        if e - s > 20: sys.exit('Ауадағы жазу 20 секундтан ұзақ болмасын')
        key = hashlib.md5(('%s|%s|%s|%s|%s' % (s, e, l['air'].get('t'), l['abox'], base.stat().st_mtime)).encode()).hexdigest()[:10]
        cache = d / ('ауада_%s.npy' % key)
        if cache.exists(): Hs = np.load(cache)
        else:
            tw, th = 540, 960
            p = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', '%.3f' % s, '-t', '%.3f' % (e - s), '-i', str(base), '-vf', 'scale=%d:%d' % (tw, th), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
            F = np.frombuffer(p, np.uint8).reshape(-1, th, tw, 3); G, free, m = [], [], None
            for i, f in enumerate(F):
                G.append(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY))
                if i % 3 == 0: m = np.where(cv2.dilate(cv2.resize(matte(f, 'ауа')[..., 0], (tw, th)), np.ones((25, 25), np.uint8)) > .08, 0, 255).astype(np.uint8)
                free.append(m)
            matte.reset()
            a = min(len(F) - 1, max(0, round((l['air'].get('t', s) - s) * FPS))); b = l['abox']; box = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]) / 2
            Hs, lost = aua.track(G, free, a, ((b[0] + b[2]) / 4, (b[1] + b[3]) / 4))
            if lost > len(F) * .1: print('НАЗАР: ауадағы жазуды ұстау қиын (%d/%d кадр): фонда зат аз немесе камера тез.' % (lost, len(F)))
            S = np.diag([2, 2, 1.]); Hs = np.array([S @ H @ np.linalg.inv(S) for H in aua.smooth(Hs, box)]); np.save(cache, Hs)
        art = np.asarray(l['art']).astype(np.float32); art = art.copy(); art[..., :3] *= art[..., 3:] / 255
        def fn(dt, Hs=Hs, art=art, at=l['at']):
            M = Hs[min(len(Hs) - 1, max(0, int(dt * FPS + 1e-6)))] @ np.array([[1, 0, at[0]], [0, 1, at[1]], [0, 0, 1.]])
            o = cv2.warpPerspective(art, M, (W, H), flags=cv2.INTER_LINEAR); al = o[..., 3:]; o[..., :3] = np.where(al > 0, o[..., :3] * 255 / np.maximum(al, 1), 0)
            return Image.fromarray(o.clip(0, 255).astype(np.uint8))
        l['fn'] = fn


FADE = 0.8                                               # бәрі жұмсақ бұлдырдан аныққа шығады


def put(fr, l, t):
    """Қабатты кадрға салу: жеңіл бұлдырдан аныққа, соңында ақырын жоғалу."""
    import numpy as np
    from PIL import Image, ImageFilter
    if not l['s'] <= t < l['e']: return
    a = 1.0
    blur = 0
    if l.get('inst'): pass
    elif l.get('sub'):
        k = min(1, (t - l['s'] + 1 / FPS) / min(0.3, (l['e'] - l['s']) * 0.3)); a, blur = k, round((1 - k) * 8)
    else:
        k = min(1, (t - l['s'] + 1 / FPS) / (0.35 if l.get('quick') else min(FADE, (l['e'] - l['s']) * 0.35))); k = 1 - (1 - k) ** 2
        a = min(k, 1, (l['e'] - t) / 0.3)
        blur = round((1 - k) * 14)
    if 'path' in l:
        if 'clip' not in l:
            l['clip'] = Clip(l['path'], l['w'], l['h'], l['start'] + (t - l['s'] if l.get('seek') else 0), l['e'] - l['s'])
            l['off'] = int((t - l['s']) * FPS) if l.get('seek') else 0
        im = Image.fromarray(l['clip'].frame(int((t - l['s']) * FPS + 1e-6) - l['off'])).convert('RGBA'); im.putalpha(l['mask'])
        if l.get('border'):
            from PIL import ImageDraw
            ImageDraw.Draw(im).rounded_rectangle([0, 0, im.width - 1, im.height - 1], 32, outline=l['border'], width=l['bw'])
        if l.get('shadow'):
            im = shadowed(im); im = im.rotate(l['rot'], Image.BICUBIC, expand=True) if l['rot'] else im
        if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
    elif 'fn' in l:
        im = l['fn'](t - l['s'])
        if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
    else:
        if l.get('shadow') and not l.get('done'):
            q = shadowed(l['img']); l['img'] = q.rotate(l['rot'], Image.BICUBIC, expand=True) if l['rot'] else q; l['done'] = True
        c = l.setdefault('cache', {})
        if blur not in c: c[blur] = l['img'].filter(ImageFilter.GaussianBlur(blur)) if blur else l['img']
        im = c[blur]
    if l.get('shadow'): l = dict(l, x=l['x'] - (im.width - (l['box'][2] - l['box'][0])) // 2, y=l['y'] - (im.height - (l['box'][3] - l['box'][1])) // 2)
    x0, y0 = max(0, l['x']), max(0, l['y'])
    x1, y1 = min(W, l['x'] + im.width), min(H, l['y'] + im.height)
    if x1 <= x0 or y1 <= y0: return
    s = np.asarray(im)[y0 - l['y']:y1 - l['y'], x0 - l['x']:x1 - l['x']].astype(np.float32)
    al = s[..., 3:] / 255 * a
    reg = fr[y0:y1, x0:x1]
    col = s[..., :3]
    if l.get('wall'):                                   # қабырғаның жарығы мен фактурасы жазуға өтеді
        lum = reg.astype(np.float32).mean(2, keepdims=True)
        tex = np.clip(lum / max(1.0, float(np.median(lum))), 0.35, 1.25)
        if l['wall'] == 'жарық':                        # проектор: жарық қосылады
            reg[:] = np.clip(reg + col * al * 0.75 * tex, 0, 255).astype(np.uint8); return
        col = np.clip(col * tex, 0, 255); al = al * 0.92
    reg[:] = (reg * (1 - al) + col * al + 0.5).astype(np.uint8)


class Matte:
    """Адамды фоннан бөлетін маска (RVM). Тек «артында» тұрған қабат бар кадрларда жұмыс істейді."""
    def __init__(self):
        import numpy as np, onnxruntime as ort
        m = Path(os.environ.get('MONTAJ_MATTE') or Path(__file__).resolve().parent / 'модель' / 'rvm_mobilenetv3_fp32.onnx')
        if not m.exists(): sys.exit('Адамды бөлетін модель жоқ: bash setup.sh')
        self.s = ort.InferenceSession(str(m), providers=['CPUExecutionProvider']); self.reset()

    def reset(self):
        self.rec = {}

    def __call__(self, fr, key='fx'):
        import cv2, numpy as np
        x = cv2.resize(fr, (720, 1280), interpolation=cv2.INTER_AREA).astype(np.float32).transpose(2, 0, 1)[None] / 255
        r = self.s.run(None, dict(zip(['src', 'r1i', 'r2i', 'r3i', 'r4i', 'downsample_ratio'], [x, *self.rec.get(key, [np.zeros((1, 1, 1, 1), np.float32)] * 4), np.array([0.375], np.float32)])))
        self.rec[key] = r[2:]; self.fgr = r[0][0]
        return cv2.resize(r[1][0, 0], (W, H), interpolation=cv2.INTER_LINEAR)[..., None]


def person(fr, a, matte):
    """Шаш пен шеттегі ескі фонның түсі тазаланады."""
    import cv2, numpy as np
    g = cv2.resize(matte.fgr.transpose(1, 2, 0), (W, H), interpolation=cv2.INTER_LINEAR) * 255
    k = np.clip((a - .9) / .1, 0, 1); return fr * k + g * (1 - k)


def ease(t, s, e, d=0.6):
    k = max(0.0, min(1.0, (t - s) / d, (e - t) / d))
    return k * k * (3 - 2 * k)


def base_fx(fr, L, t, matte):
    """Кадрдың өзі өзгеретін әдістер: «бет» — видео түсті бетте кішірейеді, «стикер» — қиылған адам жаңа фонда."""
    import cv2, numpy as np
    for l in L:
        if not l.get('base') or not l['s'] <= t < l['e']: continue
        if l['base'] == 'зум':                          # ақырын жақындау: x, y — қай жерге
            z = 1 + (l.get('scale', 1.15) - 1) * ease(t, l['s'], l['e'], l.get('d', 1.2)); cx, cy = l['cx'], l['cy']
            if z > 1.0005: fr[:] = cv2.warpAffine(fr, np.float32([[z, 0, cx * (1 - z)], [0, z, cy * (1 - z)]]), (W, H), flags=cv2.INTER_LINEAR)
            continue
        k = ease(t, l['s'], l['e'], 0.6)
        if l['base'] == 'фон':                          # видеоның басында және соңында фон бірден тұрады
            if l['s'] < 0.1: k = 1.0 if t < l['e'] - 0.6 else k
            if l['e'] >= l.get('end', 1e9) - 0.1 and t > l['s'] + 0.6: k = 1.0
        if l['bg'] == 'бұлдыр' if l['base'] == 'фон' else False:
            a = matte(fr, 'фон'); sm = lambda q: cv2.resize(q, (W // 4, H // 4), interpolation=cv2.INTER_AREA); b = l.get('blur', 22) / 4
            m = 1 - np.clip(sm(a)[..., None] * 1.15, 0, 1); q = cv2.GaussianBlur(sm(fr).astype(np.float32) * m, (0, 0), b); u = cv2.GaussianBlur(m, (0, 0), b)[..., None]
            wide = cv2.GaussianBlur(sm(fr).astype(np.float32), (0, 0), b * 3); bg = cv2.resize(np.where(u > .02, q / np.maximum(u, .02), wide), (W, H), interpolation=cv2.INTER_CUBIC)
            a = a * k + (1 - k); fr[:] = (fr * a + bg * (1 - a)).clip(0, 255).astype(np.uint8); continue
        if 'bgclip' in l:
            if 'clip' not in l:
                l['clip'] = Clip(l['bgclip'], W, H, l.get('from', 0) + (t - l['s'] if l.get('seek') else 0), l['e'] - l['s'], loop=True); l['off'] = int((t - l['s']) * FPS) if l.get('seek') else 0
            bg = l['clip'].frame(int((t - l['s']) * FPS + 1e-6) - l['off']).astype(np.float32)
        elif 'tall' in l:
            o = int((t - l['s']) * l.get('scroll', 130)) % max(1, l['tall'].height - H); bg = np.asarray(l['tall'].crop((0, o, W, o + H))).astype(np.float32)
        elif 'bgimg' in l: bg = np.asarray(l['bgimg']).astype(np.float32)
        else: bg = np.full((H, W, 3), [int(l.get('bg', '#FFFFFF')[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        if l.get('deco'): bg = deco(bg, l, t)
        if l['base'] == 'фон':
            a = matte(fr, 'фон'); F = person(fr, a, matte)
            if 'scale' in l or 'dy' in l or 'dx' in l:       # адамды жылжыту: үстелдің, ноутбуктің кесілген жері кадрдан шығып кетеді
                z = 1 + (l.get('scale', 1) - 1) * k; M = np.float32([[z, 0, W / 2 * (1 - z) + l.get('dx', 0) * k], [0, z, 800 * (1 - z) + l.get('dy', 0) * k]])
                a = cv2.warpAffine(a[..., 0], M, (W, H))[..., None]; F = cv2.warpAffine(F, M, (W, H), borderMode=cv2.BORDER_REPLICATE); fr[:] = cv2.warpAffine(fr, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            fr[:] = (fr * (1 - k) + (F * a + bg * (1 - a)) * k).clip(0, 255).astype(np.uint8); continue
        if l['base'] == 'стикер':
            a = matte(fr, 'фон'); z = 1 - (1 - l.get('scale', 0.8)) * k
            M = np.float32([[z, 0, (l['cx'] - W / 2) * k + W / 2 * (1 - z)], [0, z, (l['cy'] - 860) * k + H * (1 - z) * 0.5]])
            r = l.get('outline', 14)
            if l.get('cut'):                            # төменгі бөлігін (үстел, ноутбук) жұмсақ шеңбермен кесу
                a = a * np.clip((H + 10 + (l['cut'] - H - 10) * min(1, k * 1.6) - np.arange(H, dtype=np.float32)) / 6, 0, 1)[:, None, None]
            A = cv2.warpAffine(a[..., 0], M, (W, H)); P = cv2.warpAffine(fr, M, (W, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            O = cv2.GaussianBlur(cv2.dilate((A > 0.5).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)), (0, 0), 1.6)[..., None]
            A = A[..., None]; q = min(1, k * 2.2); O = O * q; out = fr * (1 - q) + bg * q; out = out * (1 - O) + 255 * O; out = out * (1 - A) + P * A
            fr[:] = out.clip(0, 255).astype(np.uint8)
            continue
        shape = l.get('shape', 'тік')
        if shape == 'бос': fr[:] = (fr * (1 - k) + bg * k).astype(np.uint8); continue
        w = l.get('w', 620)
        if shape == 'шеңбер':                           # бастапқы кадрдан шаршы алынады: src = [x, y, қабырғасы]
            sx, sy, q = l.get('src', [40, 560, 1000]); src = (sx, sy, q, q); h = w; rad = w / 2
        else: src = (0, 0, W, H); h = w * H / W; rad = l.get('radius', 36)
        mix = lambda a, b: a + (b - a) * k
        S = [mix(a, b) for a, b in zip((0, 0, W, H), src)]
        D = [mix(a, b) for a, b in zip((0, 0, W, H), (l['cx'] - w / 2, l['cy'] - h / 2, w, h))]
        M = np.float32([[D[2] / S[2], 0, D[0] - S[0] * D[2] / S[2]], [0, D[3] / S[3], D[1] - S[1] * D[3] / S[3]]])
        P = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        yy, xx = np.ogrid[0:H, 0:W]; rr = rad * k
        qx = np.abs(xx + 0.5 - D[0] - D[2] / 2) - (D[2] / 2 - rr); qy = np.abs(yy + 0.5 - D[1] - D[3] / 2) - (D[3] / 2 - rr)
        dist = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rr
        m = np.clip(0.5 - dist, 0, 1)[..., None]
        if l.get('border'):
            c = np.array([int(l['border'][i:i + 2], 16) for i in (1, 3, 5)], np.float32); o = np.clip(0.5 - dist + l.get('bw', 12) * k, 0, 1)[..., None]
            bg = bg * (1 - o) + c * o
        fr[:] = (bg * (1 - m) + P * m + 0.5).astype(np.uint8)


def compose(fr, L, t, matte):
    """Ретімен: артындағы қабаттар -> адам -> қалғаны."""
    import numpy as np
    base_fx(fr, L, t, matte)
    back = [l for l in L if l.get('behind') and l['s'] <= t < l['e']]
    if back:
        clean = fr.copy(); a = matte(clean)
        for l in back: put(fr, l, t)
        fr[:] = (fr * (1 - a) + clean * a + 0.5).astype(np.uint8)
    elif matte:
        on = [l for l in L if l['s'] <= t < l['e']]
        if not any(l.get('base') in ('стикер', 'фон') for l in on): matte.rec.pop('фон', None)
        if not any(l.get('contour') for l in on): matte.rec.pop('fx', None)
    for l in L:
        if l.get('contour'):
            if l['s'] <= t < l['e']: outline(fr, l, t, matte(clean if back else fr))
        elif l.get('blurbox'):                          # нөмір, ат, бет сияқты жерді жасыру
            if l['s'] <= t < l['e']:
                import cv2
                x0, y0 = max(0, int(l['bx'] - l['w'] / 2)), max(0, int(l['by'] - l['h'] / 2)); g = fr[y0:y0 + int(l['h']), x0:x0 + int(l['w'])]
                if g.size: g[:] = cv2.GaussianBlur(cv2.resize(cv2.resize(g, (max(1, g.shape[1] // 28), max(1, g.shape[0] // 28)), interpolation=cv2.INTER_AREA), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR), (0, 0), 10)
        elif not l.get('behind') and not l.get('base'): put(fr, l, t)


def grade(plan):
    """Түс: plan['grade'] = {brightness, contrast, saturation, warmth, lut}"""
    g = plan.get('grade') or {}; f = []
    if g.get('lut'): f.append("lut3d=file='%s'" % str(ROOT / g['lut']).replace("'", r"\'"))
    if any(k in g for k in ('brightness', 'contrast', 'saturation')): f.append('eq=brightness=%s:contrast=%s:saturation=%s' % (g.get('brightness', 0), g.get('contrast', 1), g.get('saturation', 1)))
    if g.get('warmth'): f.append('colorbalance=rm=%s:bm=%s' % (g['warmth'], -g['warmth']))
    return ['-vf', ','.join(f)] if f else []


def needs_matte(L): return any(l.get('behind') or l.get('base') in ('стикер', 'фон') or l.get('contour') or 'air' in l for l in L)


def grab(video, t, fx=()):
    import numpy as np
    b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', '%.3f' % t, '-i', str(video), *fx, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                       capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(H, W, 3).copy() if len(b) == W * H * 3 else None


def face(fr):
    import cv2
    g = cv2.cvtColor(fr[::2, ::2], cv2.COLOR_RGB2GRAY)
    c = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    r = c.detectMultiScale(g, 1.1, 6, minSize=(90, 90))
    if not len(r): return None
    x, y, w, h = [int(v) * 2 for v in max(r, key=lambda q: q[2] * q[3])]
    return (x, int(y - h * 0.3), x + w, int(y + h * 1.1))         # шашымен бірге


def hit(a, b):
    return a and b and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def still(d, plan, L, t, matte):
    """Бір кадр, барлық қабатымен. Қайтарады: кадр, бет орны, көрініп тұрған қабаттар."""
    fr = grab(d / 'base.mov', min(t, plan['dur'] - 0.1), grade(plan))
    if fr is None: return None, None, []
    bs = [dict(l, seek=True, end=plan['dur']) for l in L if l.get('base') and l['s'] <= t < l['e']]
    if matte:
        matte.reset()
        if any(l['base'] in ('стикер', 'фон') for l in bs):
            for _ in range(3): matte(fr, 'фон')
    base_fx(fr, bs, t, matte)
    fc = face(fr); now = [dict(l, seek=True) for l in L if l['s'] <= t < l['e'] and not l.get('base')]
    if matte and any(l.get('behind') or l.get('contour') for l in now):
        for _ in range(3): matte(fr)                    # маска бірнеше кадрда тұрақтанады
    compose(fr, now, t, matte)
    for l in bs + now:
        if 'clip' in l: l['clip'].p.kill()
    return fr, fc, now


def board(name):
    from PIL import Image, ImageDraw
    d = work(name); plan = load(d / 'жоспар.json'); L = build(plan)
    bad, noface = [], 0
    matte = Matte() if needs_matte(L) else None
    air_track(d, L, matte)
    for l in L:
        b = l.get('abox') or l['box']
        if b and (b[0] < SAFE[0] - 1 or b[1] < SAFE[1] or b[2] > SAFE[2] + 1 or b[3] > SAFE[3]): bad.append('қауіпті аймақта: ' + l['what'])
        if l['e'] > plan['dur'] + 0.05: bad.append('видеодан ұзын: ' + l['what'])
    items = [l for l in L if not l.get('sub') and not l.get('quick')]
    if any(l.get('base') in ('бет', 'стикер') and l['s'] < 1.5 for l in L): bad.append('видео адамнан басталуы керек: бет/стикер кейінірек')
    ts = sorted({round((l['s'] + l['e']) / 2, 2) for l in items if l['e'] - l['s'] < 15})
    ts = [t for i, t in enumerate(ts) if i + 1 == len(ts) or ts[i + 1] - t > 0.7]
    subs = [s for s in plan['subs'] if not any(abs((s['s'] + s['e']) / 2 - t) < 1.5 for t in ts)] or ([] if ts else [{'s': plan['dur'] * i / 8, 'e': plan['dur'] * (i + 1) / 8} for i in range(8)])
    need = max(0, 12 - len(ts))
    ts = sorted(ts + [round((s['s'] + s['e']) / 2, 2) for s in subs[::max(1, len(subs) // max(1, need) + 1)][:need]])
    cells = []
    one = ROOT / 'Раскадровка' / name; shutil.rmtree(one, ignore_errors=True); one.mkdir(parents=True)
    for t in ts:
        fr, fc, now = still(d, plan, L, t, matte)
        if fr is None: bad.append('кадр оқылмады: %.1f' % t); continue
        noface += fc is None
        for l in now:
            if fc and not l.get('behind') and hit(l['box'], fc): bad.append('%.1f с — басқа тиіп тұр: %s' % (t, l['what']))
        im = Image.fromarray(fr); im.resize((540, 960), Image.LANCZOS).save(one / ('%02d.jpg' % (len(cells) + 1)), quality=82)
        cells.append((t, im.resize((360, 640), Image.LANCZOS)))
    save(one / 'кадрлар.json', [{'img': '%02d.jpg' % (i + 1), 'time': '%d:%04.1f' % (t // 60, t % 60), 'say': ' '.join(s['text'].replace('*', '') for s in plan['subs'] if s['s'] < t + 1.5 and s['e'] > t - 1.5)} for i, (t, _) in enumerate(cells)])
    cols = 4; rows = (len(cells) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 380 + 20, rows * 700 + 20), '#F4F1EA'); dr = ImageDraw.Draw(sheet); f = font('жай', 28)
    for i, (t, im) in enumerate(cells):
        x, y = 20 + i % cols * 380, 20 + i // cols * 700
        sheet.paste(im, (x, y)); dr.text((x, y + 648), '%d.  %d:%04.1f' % (i + 1, t // 60, t % 60), font=f, fill='#222222')
    out = ROOT / 'Раскадровка' / (name + '.jpg'); sheet.save(out, quality=90)
    print('Раскадровка:', out); print('Әр кадр бөлек:', one)
    print('ТЕКСЕРУ: ' + ('бәрі дұрыс' if not bad else '\n - ' + '\n - '.join(dict.fromkeys(bad))))
    if noface: print('Бет табылмаған кадр: %d — көзбен қара.' % noface)


def cover(name):
    """Мұқаба: plan['cover'] = {"t": 2.4, "items": [...]} — item түрлері видеодағыдай, s/e керек емес."""
    from PIL import Image
    d = work(name); plan = load(d / 'жоспар.json'); c = plan.get('cover')
    if not c: sys.exit('жоспар.json ішінде cover жоқ')
    t = c['t']; one = dict(plan, subs=[], items=[dict(i, s=t - 1.5, e=t + 1.5) for i in c['items']]); L = build(one)
    for l in L: l.pop('quick', None)
    matte = Matte() if needs_matte(L) else None
    air = [l for l in L if 'air' in l]
    if air: sys.exit('Мұқабада «ауада» орнына «жазу» қолдан')
    fr, fc, now = still(d, one, L, t, matte); out = ROOT / 'Дайын' / (name + '_мұқаба.jpg'); out.parent.mkdir(exist_ok=True)
    if fr is None: sys.exit('Кадр оқылмады')
    Image.fromarray(fr).save(out, quality=95); print('Мұқаба:', out)
    for l in now:
        b = l['box']
        if b and (b[1] < 240 or b[3] > 1680): print('НАЗАР: профильде кесіліп қалады (240-1680 аралығы көрінеді):', l['what'])
        if fc and not l.get('behind') and hit(b, fc): print('НАЗАР: басқа тиіп тұр:', l['what'])


def cutout(a):
    """Адамды фоннан қию: жасыл фон (CapCut-та бір басып алып тасталады) немесе мөлдір."""
    import numpy as np
    src = Path(a.video).resolve(); od = ROOT / 'Дайын'; od.mkdir(exist_ok=True); info = probe(src)
    out = od / (src.stem + ('_мөлдір.mov' if a.clear else '_жасыл.mp4')); matte = Matte(); green = np.array([0, 255, 0], np.float32)
    r = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(src), '-vf', vf(info), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    enc = ['-c:v', 'prores_ks', '-profile:v', '4444', '-pix_fmt', 'yuva444p10le', '-c:a', 'pcm_s16le'] if a.clear else ['-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart']
    w = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba' if a.clear else 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-', '-i', str(src), '-map', '0:v', '-map', '1:a?', *enc, str(out)], stdin=subprocess.PIPE)
    first = True
    while True:
        b = r.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        fr = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        if first: [matte(fr) for _ in range(3)]; first = False
        al = matte(fr); F = person(fr, al, matte)
        o = np.concatenate([F, al * 255], 2) if a.clear else F * al + green * (1 - al)
        w.stdin.write(o.clip(0, 255).astype(np.uint8).tobytes())
    w.stdin.close()
    if w.wait() or r.wait(): sys.exit('Қию бітпеді')
    print('Қиылды: %s | %.1f МБ' % (out, out.stat().st_size / 1e6))


def join(a):
    """Бірнеше видеоны біріктіру (дыбысы жоғы тыныш болып қосылады)."""
    fs = [Path(f).resolve() for f in a.videos]; inp, f = [], []
    for i, q in enumerate(fs):
        info = probe(q); inp += ['-i', q]
        f.append('[%d:v]%s,setpts=PTS-STARTPTS[v%d]' % (i, vf(info), i))
        f.append(('[%d:a]aresample=48000,aformat=channel_layouts=stereo,apad' % i if info['audio'] else 'anullsrc=r=48000:cl=stereo') + ',atrim=0:%.3f,asetpts=PTS-STARTPTS[a%d]' % (info['dur'], i))
    f.append(''.join('[v%d][a%d]' % (i, i) for i in range(len(fs))) + 'concat=n=%d:v=1:a=1[v][a]' % len(fs))
    out = Path(a.out); run(['ffmpeg', '-nostdin', '-y', *inp, '-filter_complex', ';'.join(f), '-map', '[v]', '-map', '[a]', *ENC, '-c:a', 'aac', '-b:a', '256k', out])
    print('Біріктірілді: %s | %.1f с' % (out, probe(out)['dur']))


CLEAN = 'highpass=f=80,afftdn=nr=14:nf=-32:tn=1,'        # шуды азайту


def loud(base, pre=''):
    """Дауысты -10 LUFS шамасына жеткізетін сүзгі: екі рет өлшеп, күшейтеді."""
    gain, f = 0.0, ''
    for _ in range(3):
        f = pre + 'acompressor=threshold=-20dB:ratio=2.5:attack=8:release=160,volume=%.2fdB,alimiter=limit=0.84:level=0' % gain
        r = run(['ffmpeg', '-nostdin', '-i', base, '-map', '0:a', '-af', f + ',ebur128', '-f', 'null', '-'])
        got = float(re.findall(r'I:\s+(-?[\d.]+) LUFS', r.stderr)[-1])
        if got < -60 or abs(got + 10) < 0.4: break
        gain = min(30, gain - 10 - got)
    return f


def render(name, draft):
    import numpy as np
    d = work(name); plan = load(d / 'жоспар.json'); L = build(plan)
    od = ROOT / 'Дайын'; od.mkdir(exist_ok=True)
    v = 1
    while (od / ('%s_v%d.mp4' % (name, v))).exists(): v += 1
    out = d / 'черновик.mp4' if draft else od / ('%s_v%d.mp4' % (name, v))
    base = d / 'base.mov'
    dur = probe(base)['dur']
    r = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(base), *grade(plan), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    own = (d / 'өз дыбысы').exists()                       # оқушы өзі монтаждаған видео: дыбысқа тиіспейміз
    cl = CLEAN if plan.get('denoise') else ''
    V = (cl + 'anull') if own else loud(base, cl)
    matte = Matte() if needs_matte(L) else None
    air_track(d, L, matte)
    for l in L: l['end'] = plan['dur']
    au = ['-i', str(base)]; mix = '[1:a]' + V + '[a]' if own else '[1:a]' + V + ',aresample=48000,alimiter=limit=0.8:level=0[a]'
    if plan.get('music'):
        au += ['-stream_loop', '-1', '-i', str(ROOT / plan['music']['file'])]
        mix = '[1:a]' + V + ',aresample=48000,asplit[v1][v2];' + ('[2:a]aresample=48000,volume=%s[m];'
               '[m][v2]sidechaincompress=threshold=0.05:ratio=6:attack=20:release=400[mm];'
               '[v1][mm]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89:level=0[a]') % plan['music'].get('volume', 0.12)
    if plan.get('sounds'):                                # оқушының өз дыбыстары
        n0 = au.count('-i') + 1; mix = mix[:-3] + '[a0]'
        for j, q in enumerate(plan['sounds']):
            au += ['-i', str(ROOT / q['file'])]; mix += ';[%d:a]aresample=48000,volume=%s,adelay=%d:all=1[z%d]' % (n0 + j, q.get('volume', 0.5), q['s'] * 1000, j)
        mix += ';[a0]' + ''.join('[z%d]' % j for j in range(len(plan['sounds']))) + 'amix=inputs=%d:duration=first:normalize=0,alimiter=limit=0.89:level=0[a]' % (len(plan['sounds']) + 1)
    size = ['-vf', 'scale=540:960'] if draft else []
    q = ['-crf', '28' if draft else '18', '-maxrate', '10M', '-bufsize', '20M']
    w = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                          *au, '-filter_complex', mix, '-map', '0:v', '-map', '[a]', *size, '-c:v', 'libx264', '-preset', 'medium', *q,
                          '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-t', '%.3f' % dur, '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    i = 0
    while True:
        b = r.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        fr = np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()
        compose(fr, L, i / FPS, matte)
        w.stdin.write(fr.tobytes()); i += 1
    for l in L:
        if 'clip' in l: l['clip'].p.kill()
    w.stdin.close()
    if w.wait() or r.wait(): sys.exit('Рендер бітпеді')
    got = probe(out)['dur']
    print('Дайын: %s | %.1f с | %.1f МБ' % (out, got, out.stat().st_size / 1e6))
    if abs(got - dur) > 0.2: sys.exit('Ұзақтығы сәйкес емес: %.2f / %.2f' % (got, dur))


# ---------- командалар ----------
def words_of(audio_src, d, a):
    wav = d / 'дауыс.wav'
    run(['ffmpeg', '-nostdin', '-y', '-i', audio_src, '-vn', '-ac', '1', '-ar', '16000', wav])
    asr = transcribe(wav, d, a.lang)
    if not asr: sys.exit('Видеодан сөз табылмады.')
    save(d / 'тану.json', asr)
    if a.text:
        words, q = align(asr, Path(a.text).read_text('utf-8'))
        print('Мәтін дауысқа сәйкестігі: %d %%%s' % (q * 100, '' if q >= 0.6 else ' — төмен, уақыты жуық'))
    else:
        words = asr; print('Мәтін берілмеді: сөздерді өзім таныдым, қатесін түзету керек.')
    return wav, words


def prep(a):
    src = Path(a.video).resolve(); name = src.stem; d = work(name)
    info = probe(src)
    if a.no_speech or not info['audio']:                    # сөзсіз видео: тек кадр, музыка, жазу
        (d / 'өз дыбысы').touch()
        save(d / 'сөздер.json', {'src': str(src), 'words': [], 'speed': a.speed}); save(d / 'кесу.json', []); do_cut(name); return
    wav, words = words_of(src, d, a)
    cuts = []
    (d / 'өз дыбысы').unlink(missing_ok=True)
    if a.keep_pauses: (d / 'өз дыбысы').touch()
    else:
        for s, e in silences(wav, info['dur'], a.pause):
            s2, e2 = (s if s < 0.05 else s + 0.14), (e if e > info['dur'] - 0.05 else e - 0.14)
            if e2 - s2 > 0.2: cuts.append([round(s2, 3), round(e2, 3), 'пауза'])
    save(d / 'сөздер.json', {'src': str(src), 'words': words, 'speed': a.speed}); save(d / 'кесу.json', cuts)
    do_cut(name)


def voice(a):
    d = work(a.name); audio = Path(a.audio).resolve()
    clips = [Path(c).resolve() for c in a.clips]
    wav, words = words_of(audio, d, a)
    dur = probe(audio)['dur']
    lay = load(d / 'кадрлар.json')                       # [{file, from, s, e}] — қолмен өзгертуге болады
    if not lay:
        ends = [w['e'] for w in words if re.search(r'[.!?…,]$', w['w'])] or [w['e'] for w in words]
        marks = [0.0]
        for i in range(1, len(clips)):
            want = dur * i / len(clips)
            c = [x for x in ends if x > marks[-1] + 0.8]
            marks.append(min(c, key=lambda x: abs(x - want)) if c else max(want, marks[-1] + 0.1))
        marks.append(dur)
        lay = [{'file': str(c), 'from': 0, 's': round(s, 3), 'e': round(e, 3)} for c, s, e in zip(clips, marks, marks[1:])]
        save(d / 'кадрлар.json', lay)
    inp, f = [], []
    for i, l in enumerate(lay):
        L = round(l['e'] * FPS) / FPS - round(l['s'] * FPS) / FPS
        if Path(l['file']).suffix.lower() in IMG:          # фото да кадр бола алады
            from PIL import Image, ImageOps
            j = d / ('фото%d.jpg' % i); ImageOps.exif_transpose(Image.open(l['file'])).convert('RGB').save(j, quality=95)
            inp += ['-loop', '1', '-framerate', str(FPS), '-t', '%.4f' % L, '-i', j]
            f.append('[%d:v]%s,trim=0:%.4f,setpts=PTS-STARTPTS[v%d]' % (i, vf({'hdr': False}), L, i)); continue
        have = probe(l['file'])['dur'] - l['from']
        if have < L: print('НАЗАР: %s қысқа (%.1f с, керегі %.1f с) — соңғы кадр тұрып қалады.' % (Path(l['file']).name, have, L))
        inp += ['-ss', str(l['from']), '-t', '%.4f' % L, '-i', l['file']]
        f.append('[%d:v]%s,tpad=stop_mode=clone:stop_duration=%.3f,trim=0:%.4f,setpts=PTS-STARTPTS[v%d]' % (i, vf(probe(l['file'])), L, L, i))
    n = len(lay)
    f.append(''.join('[v%d]' % i for i in range(n)) + 'concat=n=%d:v=1:a=0[v]' % n)
    run(['ffmpeg', '-nostdin', '-y', *inp, '-i', audio, '-filter_complex', ';'.join(f), '-map', '[v]', '-map', '%d:a' % n, *ENC, '-c:a', 'pcm_s16le', '-ar', '48000', d / 'base.mov'])
    make_plan(a.name, words, dur)
    print('Озвучка: %.1f с, кадр: %d' % (dur, n))


def check():
    ok = True
    for t in ('ffmpeg', 'ffprobe'):
        if not shutil.which(t): print('жоқ:', t); ok = False
    mods = ['PIL', 'numpy', 'cv2', 'onnxruntime'] + ([] if os.environ.get('MONTAJ_WHISPER_CLI') else ['faster_whisper'])
    for m in mods:
        try: __import__(m)
        except ImportError: print('жоқ:', m); ok = False
    if not (os.environ.get('MONTAJ_MATTE') or (Path(__file__).resolve().parent / 'модель' / 'rvm_mobilenetv3_fp32.onnx').exists()):
        print('жоқ: адамды бөлетін модель'); ok = False
    if ok and not os.environ.get('MONTAJ_WHISPER_CLI'):      # сөз тану шынымен істей ме: модель жүктелген бе, дыбыс ашыла ма
        import tempfile, wave
        try:
            from faster_whisper import decode_audio, download_model
            download_model('medium', local_files_only=True)
            with tempfile.TemporaryDirectory() as t:
                with wave.open(t + '/a.wav', 'wb') as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(bytes(16000))
                decode_audio(t + '/a.wav')
        except Exception as e: print('істемейді: сөз тану (субтитр):', str(e)[:200]); ok = False
    names = [p.parent.name for p in sorted(STYLE_DIR.glob('*/паспорт.md'))]
    print('Стильдер:', ', '.join(names) if names else 'бос')
    print('БӘРІ ДАЙЫН' if ok else 'ТОЛЫҚ ЕМЕС: bash setup.sh'); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='c', required=True); s.add_parser('check')
    q = s.add_parser('prep'); q.add_argument('video'); q.add_argument('--text'); q.add_argument('--lang', default='kk')
    q.add_argument('--pause', type=float, default=0.6); q.add_argument('--keep-pauses', action='store_true'); q.add_argument('--no-speech', action='store_true'); q.add_argument('--speed', type=float, default=1)
    q = s.add_parser('voice'); q.add_argument('name'); q.add_argument('--audio', required=True); q.add_argument('--clips', nargs='+', required=True)
    q.add_argument('--text'); q.add_argument('--lang', default='kk')
    q = s.add_parser('join'); q.add_argument('out'); q.add_argument('videos', nargs='+')
    q = s.add_parser('cutout'); q.add_argument('video'); q.add_argument('--clear', action='store_true')
    for c in ('cut', 'board', 'cover', 'render'): q = s.add_parser(c); q.add_argument('name')
    q.add_argument('--draft', action='store_true')
    a = p.parse_args()
    {'check': check, 'prep': lambda: prep(a), 'voice': lambda: voice(a), 'cut': lambda: do_cut(a.name),
     'board': lambda: board(a.name), 'cover': lambda: cover(a.name), 'cutout': lambda: cutout(a), 'join': lambda: join(a), 'render': lambda: render(a.name, a.draft)}[a.c]()
