"""Convert every public CSI archive to one common format, one .npz per recording.
A   : float32 [packet, column]   channel amplitude as delivered by the chip
t   : float64 [packet]           arrival time in seconds
sc  : float32 [column]           subcarrier position in MHz relative to the carrier
look: int16   [column]           index of the 20 MHz look (one antenna, one 20 MHz sub-band) a column belongs to
y   : int8    [packet]           0 empty room, 1 person present but still, 2 person moving, 3 small in-place movement, -1 unknown
meta: recording, receiver chip, link (room / antenna / position), session
usage: python prep.py <dataset> [...]   with wall do3 rip bed rpi intel i5300 asus (main comparison) and heldout (three held-out collections)"""
import sys, os, io, json, zipfile, base64, glob
import numpy as np

from paths import RAW, COMMON as OUT
DF = 0.3125                                                    # legacy / HT / VHT subcarrier spacing in MHz


def save(ds, rec, A, t, sc, look, y, chip, link, session, **kw):
    t = np.asarray(t, float); o = np.argsort(t, kind='stable')
    np.savez(f'{OUT}{ds}__{rec}.npz', A=np.asarray(A, 'float32')[o], t=t[o] - t.min(), sc=np.asarray(sc, 'float32'),
             look=np.asarray(look, 'int16'), y=np.broadcast_to(np.asarray(y, 'int8'), (len(t),))[o], ds=ds, rec=rec, chip=chip, link=link, session=session, **kw)
    print(f'{ds:8s} {rec:28s} {len(t):7d} packets {t.max()-t.min():8.1f} s {len(t)/(t.max()-t.min()):6.1f} Hz  {A.shape[1]:4d} columns', flush=True)


HT = np.r_[-28:0, 1:29]                                        # 56 populated HT20 subcarriers
LL = np.r_[-26:0, 1:27]                                        # 52 populated legacy subcarriers


def wall():
    z = zipfile.ZipFile(RAW + 'wallhack.zip'); col = np.r_[68:96, 97:125]          # populated HT-LTF columns; the index list published with the data set is two columns off
    for sc in ('LOS', 'NLOS'):
        for ant in ('BQ', 'PIFA'):
            for f in ['b1'] + [f'w{i}' for i in range(1, 6)] + [f'ww{i}' for i in range(1, 6)]:
                H, ts = [], []
                for l in z.open(f'wallhack1.8k/{sc}/{ant}/{f}.csv').read().decode('utf8', 'ignore').splitlines()[1:]:
                    a, b = l.find('['), l.find(']')
                    if a < 0 or b < 0: continue
                    v = np.array(l[a + 1:b].split(','), dtype=np.int16)
                    if len(v) == 256: H.append(v); ts.append(int(l[:a].split(',')[18]))
                H = np.array(H, 'float32'); A = np.hypot(H[:, 1::2], H[:, 0::2])[:, col]; ts = np.unwrap(np.array(ts, float), period=2 ** 32) / 1e6
                save('wall', f'{sc}_{ant}_{f}', A, ts, HT * DF, np.zeros(56), 0 if f == 'b1' else 2, 'ESP32-S3', f'{sc}_{ant}', f, act=0 if f == 'b1' else 1 if len(f) == 2 else 2)


def do3():
    z = zipfile.ZipFile(RAW + '3do.zip')
    for n in sorted(i for i in z.namelist() if i.endswith('csiposreg.csv')):
        _, d, s, _ = n.split('/'); H, ts = [], []
        for l in z.open(n).read().decode('utf8', 'ignore').splitlines()[1:]:
            a, b = l.find('['), l.find(']')
            if a < 0 or b < 0: continue
            v = np.array(l[a + 1:b].split(','), dtype=np.int16)
            if len(v) == 256: H.append(v); ts.append(int(l[:a].split(',')[18]))
        H = np.array(H, 'float32'); H = H[:, 1::2] + 1j * H[:, 0::2]; ts = np.unwrap(np.array(ts, float), period=2 ** 32) / 1e6
        col = np.r_[68:96, 97:125]
        save('do3', f'{d}_{s}', np.abs(H[:, col]), ts, HT * DF, np.zeros(56), {'b': 0, 'w': 2, 's': 1, 'l': 1}[s[0]], 'ESP32-S3', d, s, act='bwsl'.index(s[0]))


def bed():
    M = {'no_presence': 0, 'still': 1, 'walking': 2, 'in_bed_activity': 3}
    for r in ('R1', 'R2', 'R3'):
        z = zipfile.ZipFile(RAW + f'bed_{r}.zip'); N = z.namelist()
        for s in sorted(set(n.split('/')[0] for n in N)):
            man = json.loads(z.read(s + '/manifest.json')); lab = [json.loads(l) for l in z.read(s + '/labels.jsonl').decode().splitlines() if l.strip()]
            I, Q, T = [], [], []
            for n in sorted(n for n in N if n.startswith(s + '/csi/')):
                f = np.load(io.BytesIO(z.read(n)), allow_pickle=False); ok = f['n_bytes'] == 104
                I.append(f['csi_i'][ok, :52]); Q.append(f['csi_q'][ok, :52]); T.append(f['ts'][ok])
            I, Q, T = np.concatenate(I), np.concatenate(Q), np.concatenate(T); y = np.full(len(T), -1, 'int8')
            ev = sorted((l['t_epoch'], l) for l in lab if l['event'] in ('label', 'session_end', 'label_end') or 'movement_type' in l)
            for (a, l), b in zip(ev, [e[0] for e in ev[1:]] + [T.max() + 1]):
                if l.get('movement_type') in M: y[(T >= a + 3) & (T < b - 3)] = M[l['movement_type']]     # 3 s guard on both sides of every label tap
            save('bed', s, np.hypot(I.astype('float32'), Q), T, LL * DF, np.zeros(52), y, 'ESP32-C5', r, s, subject=man.get('subject_id', ''))


def rip():
    for p in sorted(glob.glob(RAW + 'rip/*.B?.csv')):
        rec = os.path.basename(p)[:-4]; run, b = rec.split('.'); C, T, S, H_ = [], [], [], []
        for l in open(p):
            f = l.rstrip('\n').split(',')
            if len(f) < 10 or f[1] != 'C': continue
            try: raw = base64.b64decode(f[-1])
            except Exception: continue
            if len(raw) != 128: continue
            C.append(np.frombuffer(raw, 'int8')); T.append(int(f[3])); S.append(int(f[6])); H_.append(int(f[0]))
        C = np.array(C, 'float32'); T = np.unwrap(np.array(T, float), period=2 ** 32) / 1e6; S = np.array(S); H_ = np.array(H_) / 1e9
        first = np.r_[True, S[1:] != S[:-1]]                                                    # one copy of every retransmitted reply
        Z = np.hypot(C[:, 0::2], C[:, 1::2]); Z = Z if Z[:, :6].max() == 0 else np.concatenate([Z[:, 32:], Z[:, :32]], 1)     # frequency order -32..31; the buffer already has it when a secondary channel is in use
        col = np.r_[6:32, 33:59]; Z = Z[first][:, col]; T = T[first]; H_ = H_[first]
        if run.startswith('e3'):
            ev = {l.split(',')[1]: int(l.split(',')[0]) / 1e9 for l in open(RAW + f'rip/{run}.events.csv').read().splitlines()[1:]}
            y = np.where(H_ < ev['walk_start'] - 3, 1, np.where((H_ > ev['walk_start'] + 3) & (H_ < ev['walk_stop'] - 3), 2, -1))
        else: y = 0
        save('rip', rec, Z, T, LL * DF, np.zeros(52), y, 'ESP32-S3', ('router_' if run[1] != '4' else 'refap_') + b, run)


def intel():
    import pandas as pd
    for p in sorted(glob.glob(RAW + 'ax_*.csv')):
        n = os.path.basename(p)[3:-4]; d = pd.read_csv(p); X = d.values; H = X[:, 2::2] + 1j * X[:, 3::2]; K = H.shape[1]; bw = int(n.split('MHz')[0])
        sc = np.linspace(-1, 1, K) * bw / 2 * (0.83 if bw == 20 else 0.98); look = ((sc + bw / 2) // 20).astype(int)
        y = 0 if 'Empty' in n else 2 if 'Walking' in n else 1
        save('intel', n, np.abs(H), X[:, 0], sc, look, y, 'Intel AX', f'{bw}MHz' + ('_b' if 'WiSENSE' in n else ''), n)


def rpi():
    """Raspberry Pi 4 (BCM43455c0, Nexmon): 3 s captures, one antenna; the frames are 20 MHz legacy frames duplicated over 80 MHz, so four looks of 52 subcarriers"""
    import struct
    z = zipfile.ZipFile(RAW + 'rpi.zip'); k = np.array([c + i for c in (-96, -32, 32, 96) for i in range(-26, 27) if i]); Y = {'nothing': 0, 'walk': 2, 'sleeping': 1}
    for n in sorted(z.namelist()):
        a = os.path.basename(n).split('_')[0]
        if a not in ('nothing', 'walk', 'sleeping', 'washingdishes', 'brushteeth', 'cook', 'getintobed', 'sitdown', 'standup', 'drink'): continue
        b = z.read(n); o = 24; H, T = [], []; e = '<' if b[:4] in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1') else '>'; ns = b[:4] in (b'\x4d\x3c\xb2\xa1', b'\xa1\xb2\x3c\x4d')
        while o + 16 <= len(b):
            s, u, c, l = struct.unpack(e + 'IIII', b[o:o + 16]); q = b[o + 16:o + 16 + c]; o += 16 + c
            if len(q) < 42 + 18 + 1024: continue
            H.append(np.frombuffer(q[-1024:], '<i2').astype('float32')); T.append(s + u / (1e9 if ns else 1e6))
        if len(H) < 150: continue
        H = np.array(H); A = np.fft.fftshift(np.hypot(H[:, 0::2], H[:, 1::2]), axes=1)[:, k + 128]
        save('rpi', os.path.basename(n)[:-5], A, T, k * DF, np.repeat(np.arange(4), 52), Y.get(a, 3), 'BCM43455', 'flat', os.path.basename(n)[:-5], act=0)


def i5300():
    """Intel 5300, one access point, single-antenna clients: 30 grouped subcarriers x 3 receive antennas, occupancy annotated per room"""
    import gzip, re, csv
    an = list(csv.DictReader(open(RAW + 'i5300_annotations.csv'))); g = np.array([-28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28])
    num = re.compile(rb'-?\d+(?:\.\d+)?')
    for n in ('128a-54', '260-4', '260-6', '260-8'):                                          # room and client
        p = RAW + f'i5300_{n}.json.gz'; room = n.split('-')[0]; A, T = [], []
        for l in gzip.open(p, 'rb'):
            v = num.findall(l)
            if len(v) != 181: continue
            q = np.array(v[1:], dtype='float32'); A.append(np.hypot(q[0::2], q[1::2])); T.append(float(v[0]))
        A = np.array(A, 'float32'); T = np.array(T); y = np.full(len(T), -1, 'int8'); occ = [r for r in an if r['room'] == room]
        for r in occ:
            m = (T >= float(r['begin_time']) + 2) & (T <= float(r['end_time']) - 2); y[m] = {'Gone': 0, 'Mobile': 2, 'Stationary': 1}.get(r['label'], -1)     # the two rooms used here have a single occupant
        save('i5300', n, A, T, np.repeat(g * DF, 3), np.tile(np.arange(3), 30), y, 'Intel 5300', n, room)


def asus():
    """Broadcom BCM43684 (Asus RT-AX82U, Nexmon): 40 MHz 802.11ax frames about every 33 ms, zero to five seated people in one office"""
    import h5py, struct
    k = np.r_[np.arange(-244, -2), np.arange(3, 245)]; k = k[: len(k) // 4 * 4]
    for p in sorted(glob.glob(RAW + 'ax40/40MHz/*people/**/capture?.mat', recursive=True)):
        q = p.split('/40MHz/')[1].split('/'); b = open(p[:-4] + '.pcap', 'rb').read(); o = 24; T = []
        while o + 16 <= len(b): s, u, c, l = struct.unpack('<IIII', b[o:o + 16]); T.append(s + u / 1e6); o += 16 + c
        with h5py.File(p, 'r') as h: v = h[[x for x in h.keys() if x != '#refs#'][0]][()]
        H = v['real'] + 1j * v['imag']; H = H.T if H.shape[0] == 512 else H; T = np.array(T); r = len(T) // len(H); T = T[::r][:len(H)]; A = np.abs(H)
        if A[:, :8].mean() > A[:, 250:262].mean(): A = np.fft.fftshift(A, axes=1)
        A = A[:, k + 256]; ok = A.min(1) > 0; A, T = A[ok], T[ok]; A = A.reshape(len(A), -1, 4).mean(2); f = k.reshape(-1, 4).mean(1) * .078125; people = int(q[0][0])
        save('asus', q[0] + '_' + '_'.join(q[1:])[:-4].replace('.', ''), A, T, f, (f > 0).astype(int), 0 if people == 0 else 2 if people == 4 else 1, 'BCM43684', 'office', q[1], act=people)     # the capture notes: with four people one walks around and one writes on a board, all others sit


def heldout():
    """held-out collections, evaluated only after the method was complete: three further ESP32-S3 boards (empty room), two larger offices with two occupants (Intel 5300), 20 MHz captures of the 802.11ax access point"""
    import pandas as pd, gzip, re, csv, h5py, struct, zipfile
    P = pd.concat([pd.read_csv(p, usecols=['node_id', 'ts_ms'] + [f'raw_{i}' for i in range(64)]) for p in sorted(glob.glob(RAW + 'tp/A_*.csv'))]) if glob.glob(RAW + 'tp/A_*.csv') else None
    if P is not None:
        for b, q in P.groupby('node_id'):
            t = q.ts_ms.values / 1e3; A = q[[f'raw_{i}' for i in range(64)]].values; i = np.r_[6:32, 33:59]                  # columns 0-5, 32 and 59-63 are always zero: frequency order -32..31
            save('c_tp', f'board{b}', A[:, i] * 100, t, (i - 32) * DF, np.zeros(52), 0, 'ESP32-S3', f'board{b}', 'A')
    an = list(csv.DictReader(open(RAW + 'i5300_annotations.csv'))); g = np.array([-28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28]); num = re.compile(rb'-?\d+(?:\.\d+)?')
    for p in sorted(glob.glob(RAW + 'i5300_G*.json.gz')):
        n = os.path.basename(p)[6:-8]; room = n.split('-')[0]; A, T = [], []
        for l in gzip.open(p, 'rb'):
            v = num.findall(l)
            if len(v) != 181: continue
            t = float(v[0]); q = np.array(v[1:], dtype='float32'); A.append(np.hypot(q[0::2], q[1::2]).astype('float16')); T.append(t)
        A, T = np.array(A), np.array(T); st = {o: np.full(len(T), 9, 'int8') for o in ('O1', 'O2')}                                   # 9 unknown, 0 left the building part, 1 seated here, 2 moves here, 5 elsewhere or at the door
        for r in an:
            if r['oid'] in st and r['room'] in ('NA', 'G19', 'G21'): m = (T >= float(r['begin_time']) + 2) & (T <= float(r['end_time']) - 2); st[r['oid']][m] = 0 if r['label'] == 'Gone' else {'Mobile': 2, 'Stationary': 1}.get(r['label'], 5) if r['room'] == room else 5
        a, b = st['O1'], st['O2']; y = np.full(len(T), -1, 'int8'); y[(a == 0) & (b == 0)] = 0; ok = (a < 9) & (b < 9); y[ok & ((a == 2) | (b == 2))] = 2; y[ok & (np.minimum(a, b) <= 1) & (np.maximum(a, b) == 1)] = 1; k = y >= 0
        save('c_i5300', n, A[k].astype('float32'), T[k], np.repeat(g * DF, 3), np.tile(np.arange(3), 30), y[k], 'Intel 5300', n, room)
    z = zipfile.ZipFile(RAW + 'ax20.zip'); tone = np.r_[np.arange(-122, -1), np.arange(2, 123)]
    for n in sorted(x for x in z.namelist() if x.endswith('.mat') and '__MACOSX' not in x and '/._' not in x):
        b = z.read(n[:-4] + '.pcap'); o = 24; T = []
        while o + 16 <= len(b): s_, u, c, l = struct.unpack('<IIII', b[o:o + 16]); T.append(s_ + u / 1e6); o += 16 + c
        with h5py.File(io.BytesIO(z.read(n)), 'r') as h: v = h[[x for x in h.keys() if x != '#refs#'][0]][()]
        H = v['real'] + 1j * v['imag']; H = H.T if H.shape[0] == 256 else H; T = np.array(T); T = T[::max(1, len(T) // len(H))][:len(H)]; A = np.abs(H)[:len(T)]
        if A[:, :8].mean() > A[:, 122:128].mean(): A = np.fft.fftshift(A, axes=1)
        k = tone[:len(tone) // 4 * 4]; A = A[:, k + 128]; ok = A.min(1) > 0; A, T = A[ok], T[ok]
        if len(A) < 500: continue
        q = n.split('/'); pp = int(q[1][0]); save('c_asus', '_'.join(q[1:])[:-4], A.reshape(len(A), -1, 4).mean(2), T, k.reshape(-1, 4).mean(1) * .078125, np.zeros(len(k) // 4), 0 if pp == 0 else 1, 'BCM43684', q[2], n, act=pp)


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
