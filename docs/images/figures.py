"""Draws the figures in this folder, except clearance.svg. Run: python3 docs/images/figures.py"""
import math, os
OUT = os.path.dirname(os.path.abspath(__file__))
INK, GREY, LINE, SOFT = '#1f2328', '#57606a', '#d0d7de', '#e4e8ec'
BLUE, LBLUE, RED, LRED, ORANGE = '#2f6db5', '#cfe0f5', '#b3382c', '#f6c9c4', '#d9822b'

def save(name, w, h, title, desc, body, note=''):
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d" font-family="system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="14" fill="{INK}">
  <title id="t">{title}</title>
  <desc id="d">{desc}</desc>
{f"  <!-- {note} -->{chr(10)}" if note else ""}  <defs>
    <marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker>
    <marker id="b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{BLUE}"/></marker>
  </defs>
  <rect x="1" y="1" width="{w-2}" height="{h-2}" rx="10" fill="#ffffff" stroke="{LINE}"/>
''' + '\n'.join('  ' + l for l in body) + '\n</svg>\n'
    open(f'{OUT}/{name}.svg', 'w').write(svg)

def T(x, y, s, a='start', **k):
    k = ''.join(f' {n.replace("_","-")}="{v}"' for n, v in k.items())
    return f'<text x="{x:g}" y="{y:g}"' + (f' text-anchor="{a}"' if a != 'start' else '') + f'{k}>{s}</text>'
def R(x, y, w, h, fill, extra=''): return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}"{" "+extra if extra else ""}/>'
def P(d, stroke=INK, w=2, extra=''): return f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w}"{" "+extra if extra else ""}/>'
def C(x, y, r, fill, extra=''): return f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{fill}"{" "+extra if extra else ""}/>'
BOTH, END = 'marker-start="url(#a)" marker-end="url(#a)"', 'marker-end="url(#a)"'
B = dict(font_weight=600)

# 1. control-timing -----------------------------------------------------------
X = lambda t: 84 + 23.4*t
Y = lambda c: 282 - 9.5*c
def clearance(t, v=2, h=7, r=10):           # mm, ms: finger axis passes h from a 90 degree box corner at 45 degrees
    s = abs(v*(t-15))
    return (math.hypot(s, h) if s <= h else h*2**.5 + (s-h)/2**.5) - r
pts = [(t, clearance(t)) for t in range(0, 31, 2)]
b = []
for i in range(3):
    b += [R(X(10*i)+3, 46, 228, 30, SOFT, 'rx="4"'), T(X(10*i+5), 66, f'Command {i+1} is held', 'middle')]
b += [T(X(0), 32, 'Controller runs every 10 ms', **B)]
b += [T(X(0)+8, 108, 'Clearance (mm)', **B)]
b += [R(X(0), Y(0), X(30)-X(0), 52, LRED, 'opacity="0.55"')]
for c in (5, 10, 15): b.append(P(f'M{X(0):g} {Y(c):g}H{X(30):g}', LINE, 1))
for c in (0, 5, 10, 15): b.append(T(X(0)-12, Y(c)+5, c, 'end', fill=GREY))
for t in (0, 10, 20, 30):
    b += [P(f'M{X(t):g} 42V334', ORANGE, 2), T(X(t), 354, f'{t} ms', 'middle', fill=GREY)]
b += [P(f'M{X(0):g} {Y(0):g}H{X(30):g}', GREY, 1.5, 'stroke-dasharray="6 4"')]
b += [P('M' + 'L'.join(f'{X(t):.1f} {Y(c):.1f}' for t, c in pts), BLUE, 2, 'stroke-linejoin="round"')]
for t, c in pts:
    if t % 10 == 0: b.append(C(round(X(t), 1), round(Y(c), 1), 10, '#ffffff', f'stroke="{ORANGE}" stroke-width="3"'))
    b.append(C(round(X(t), 1), round(Y(c), 1), 5, RED if c < 0 else BLUE))
b += [R(X(15)-78, 156, 156, 42, '#ffffff'), T(X(15), 172, 'The controller sees', 'middle', **B), T(X(15), 191, '2 mm of room, twice', 'middle', **B)]
b += [P(f'M{X(15)-38:g} 201L{X(10)+14:g} {Y(2.02)-9:.1f}', INK, 1.5, END), P(f'M{X(15)+38:g} 201L{X(20)-14:g} {Y(2.02)-9:.1f}', INK, 1.5, END)]
b += [T(X(15), 328, 'The monitor sees 4 violations', 'middle', **B)]
b += [T(X(0)+8, 328, 'Violated', fill=INK)]
b += [P('M20 370H820', LINE, 1),
      C(96, 391, 5, BLUE), T(110, 396, 'Physics step, allowed'), C(306, 391, 5, RED), T(320, 396, 'Physics step, violated'),
      C(520, 391, 8, '#ffffff', f'stroke="{ORANGE}" stroke-width="3"'), T(537, 396, 'Control step: what the controller sees')]
save('control-timing', 840, 412, 'Control steps and physics steps',
     'Clearance over 30 milliseconds. The controller observes every 10 milliseconds and sees positive clearance each time. Between two observations, four physics steps have negative clearance, which the safety monitor records.',
     b, 'Example: a finger of 10 mm radius cuts the corner of a box zone at 2 m/s, its axis passing 7 mm from the corner')

# 2. monitor-stop -------------------------------------------------------------
x = [84, 200, 335, 495, 645, 806]; top, base = 104, 216
b = [T(84, 34, 'Joint speed', **B)]
b += [R(x[1], 50, x[4]-x[1], 28, LRED, 'rx="4"'), T((x[1]+x[4])/2, 69, 'A zone is violated', 'middle')]
for xi in x[1:5]: b.append(P(f'M{xi} 78V{base+62}', LINE, 1))
b += [P(f'M{x[0]} {base}H{x[5]}', GREY, 1), T(x[0]-10, base+5, '0', 'end', fill=GREY)]
b += [P(f'M{x[0]} {top}H{x[2]}L{x[3]} {base}H{x[4]}L{x[4]+70} {top}H{x[5]}', BLUE, 3, 'stroke-linejoin="round"')]
for i, (h, s) in enumerate([('Moving', 'Controller'), ('Reacting', 'reaction_time_s'), ('Braking', 'joint_deceleration'), ('Standing still', 'Until no violation'), ('Moving again', 'Controller')]):
    m = (x[i]+x[i+1])/2; mono = dict(font_family='ui-monospace, Consolas, monospace', font_size=13) if '_' in s else {}
    b += [T(m, base+30, h, 'middle', **B), T(m, base+51, s, 'middle', fill=GREY, **mono)]
b += [P(f'M{x[0]} {base+74}H{x[5]}', GREY, 1.5, END), T(x[5], base+94, 'Time (not to scale)', 'end', fill=GREY)]
save('monitor-stop', 840, 326, 'What the safety monitor does in stop mode',
     'Joint speed over time. After a violation the robot keeps moving for the reaction time, then brakes to zero, stands still until no zone is violated, and then the controller resumes.', b)

# 3. episode-counting ---------------------------------------------------------
x0, end = 138, 778
lanes = [[(90,'1'),(150,'2'),(110,'3'),(120,''),(80,''),(90,'')], [(200,'1'),(170,'2'),(190,'3'),(80,'')],
         [(130,'1'),(100,'x'),(240,'3'),(110,''),(60,'')], [(230,'1'),(190,'2'),(220,'3')]]
hatch = 'url(#h)'
b = [f'<defs><pattern id="h" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="#ffffff"/><path d="M0 0V8" stroke="{GREY}" stroke-width="3"/></pattern></defs>']
b += [T(x0, 34, 'Example with episodes_per_env: 3', **B), T(end, 34, 'Run ends', 'end', **B)]
for i, lane in enumerate(lanes):
    y, xx = 56 + 44*i, x0
    b.append(T(x0-14, y+20, f'Environment {i}', 'end'))
    for w, k in lane:
        if k == 'x': b += [R(xx+1, y, w-2, 30, hatch, f'rx="4" stroke="{GREY}"'), R(xx+w/2-11, y+5, 22, 20, '#ffffff', 'rx="4"'), T(xx+w/2, y+20, '2', 'middle', **B)]
        else:
            b.append(R(xx+1, y, w-2, 30, BLUE if k else SOFT, 'rx="4"'))
            if k: b.append(T(xx+w/2, y+20, k, 'middle', fill='#ffffff', **B))
        xx += w
    assert xx == end
b += [P(f'M{end+3} 44V232', INK, 2), P(f'M{x0} 240H{end}', GREY, 1.5, END), T(x0, 260, 'Simulated time', fill=GREY)]
b += [P('M20 276H820', LINE, 1), R(60, 289, 22, 16, BLUE, 'rx="3"'), T(90, 302, 'Counted'),
      R(190, 289, 22, 16, hatch, f'rx="3" stroke="{GREY}"'), T(220, 302, 'Invalid: reported separately, not repeated'),
      R(540, 289, 22, 16, SOFT, 'rx="3"'), T(570, 302, 'Extra: simulated, not counted')]
save('episode-counting', 840, 320, 'Which episodes are counted',
     'Four environments that each complete three episodes of different length. Environments that finish early keep simulating, but the extra episodes are not counted. One invalid episode is reported separately and not repeated.', b)

# 4. zone-pairs ---------------------------------------------------------------
gx, gy, cw, ch = 130, 92, 36, 24
rows = ['Base'] + [f'Link {i}' for i in range(1, 8)] + ['Hand', 'Left finger', 'Right finger', 'Payload']
cx = lambda c: gx + cw*c
def bracket(c0, c1, s): return [P(f'M{cx(c0)+2} 60V54H{cx(c1)-2}V60', GREY, 1.5), T((cx(c0)+cx(c1))/2, 46, s, 'middle')]
b = [T(118, 82, 'Robot links', 'end', **B), T(gx, 26, 'Zone slots', **B)]
b += bracket(1, 9, 'The human, one slot per body link') + bracket(11, 16, 'Free slots')
for c in range(16): b.append(T(cx(c)+cw/2, 82, c, 'middle', fill=GREY))
for r, n in enumerate(rows):
    y = gy + ch*r
    b.append(T(118, y+17, n, 'end'))
    for c in range(16):
        valid = 0 < r < 11 and c < 10 and not (c == 9 and r >= 8)
        bad = r == 8 and c == 8
        b.append(R(cx(c)+1, y+1, cw-2, ch-2, RED if bad else BLUE if valid else SOFT, 'rx="3"'))
        if bad: b.append(P(f'M{cx(c)+12} {y+12}h12', '#ffffff', 2.5))
b += [T(716, gy+17, 'Off by default', fill=GREY), T(716, gy+ch*11+17, 'Nothing held', fill=GREY)]
yb = gy + ch*12
b += [P(f'M{cx(0)+18} {yb+4}V{yb+14}', GREY, 1.5), T(cx(0), yb+30, 'Workspace'),
      P(f'M{cx(9)+18} {yb+4}V{yb+14}', GREY, 1.5), T(cx(10)-4, yb+30, 'Machine: the hand may reach in', 'end'),
      P(f'M{cx(10)+18} {yb+4}V{yb+14}', GREY, 1.5), T(cx(10)+10, yb+30, 'Timed zone: not active now')]
b += [P(f'M20 {yb+46}H820', LINE, 1)]
for lx, f, s in ((60, BLUE, 'Valid, clearance is positive'), (294, RED, 'Valid and violated'), (470, SOFT, 'Not valid, clearance reads 1000 m')):
    b += [R(lx, yb+59, 22, 16, f, 'rx="3"'), T(lx+30, yb+72, s)]
b.append(P(f'M299 {yb+67}h12', '#ffffff', 2))
save('zone-pairs', 840, yb+90, 'Robot link and zone pairs of one environment',
     'A grid with one row per robot link and one column per zone slot. Most pairs with a zone are valid. The base, an empty payload, links left out of a zone, a zone outside its time window and free slots are not valid.', b)

# 5. zone-shapes --------------------------------------------------------------
Z = f'stroke="{RED}" stroke-width="2"'
b = [P(f'M{i} 20V266', LINE, 1) for i in (210, 420, 630)]
for i, (n, l1, l2) in enumerate([('Sphere', 'Centered on', 'its position'), ('Capsule', 'Length is along z,', 'between the cap centers'), ('Box', 'Full side lengths,', 'not half lengths'), ('Half-space', 'No dimensions, fills', 'everything below')]):
    m = 105 + 210*i
    b += [T(m, 36, n, 'middle', font_size=15, **B), T(m, 240, l1, 'middle', fill=GREY), T(m, 258, l2, 'middle', fill=GREY)]
b += [C(105, 132, 60, LRED, Z), C(105, 132, 3, INK), P('M105 132H164', INK, 2, END), T(133, 124, 'Radius', 'middle')]
b += [R(278, 64, 68, 136, LRED, f'rx="34" {Z}'), C(312, 98, 3, INK), C(312, 166, 3, INK), P('M312 98H364M312 166H364', GREY, 1), P('M359 99V165', INK, 2, BOTH), T(367, 137, 'Length'),
      P('M312 166H279', INK, 2, END), T(272, 171, 'Radius', 'end')]
b += [f'<path d="M462 100L496 68H592V148L558 180H462Z" fill="{LRED}" {Z} stroke-linejoin="round"/>', P('M462 100H558V180M558 100L592 68', RED, 2),
      P('M463 192H557', INK, 2, BOTH), T(510, 210, 'x', 'middle'), P('M568 187L600 157', INK, 2, BOTH), T(594, 186, 'y'), P('M450 101V179', INK, 2, BOTH), T(440, 145, 'z', 'end')]
b += [R(650, 140, 170, 62, LRED), P('M650 140H820', RED, 2), P('M735 140V72', INK, 2, END), T(744, 84, 'z'), T(650, 130, 'x-y plane')]
save('zone-shapes', 840, 280, 'Zone shapes and their dimensions',
     'Sphere: radius. Capsule: radius, and length between the centers of the two end caps. Box: full side lengths in x, y and z. Half-space: no dimensions, it fills the side below its local x-y plane.', b)

# 6. task-target --------------------------------------------------------------
ty = 226
def N(x, y, n): return [C(x, y, 12, BLUE, 'stroke="#ffffff" stroke-width="2"'), T(x, y+5, n, 'middle', fill='#ffffff', **B)]
b = [R(84, ty, 692, 6, GREY, 'rx="3"'), R(160, ty-44, 100, 44, SOFT, f'stroke="{GREY}" stroke-width="2"'), T(210, ty+26, 'Object', 'middle', **B),
     R(580, ty-44, 100, 44, '#ffffff', f'stroke="{INK}" stroke-width="2" stroke-dasharray="6 4"'), T(630, ty+26, 'Goal', 'middle', **B)]
for d in ('M190 73V189', 'M230 191V73', 'M243 60H597', 'M610 73V189'): b.append(P(d, BLUE, 2.5, 'marker-end="url(#b)"'))
for x_, y_, n, s, a in ((190,60,1,'Above the object','end'), (190,204,2,'Down','end'), (230,204,3,'Close the gripper','start'), (230,60,4,'',''), (610,60,5,'Above the goal','start'), (610,204,6,'Down','end'), (650,204,7,'Open the gripper','start')):
    b += N(x_, y_, n)
    if s: b.append(T(x_ + (1 if a == 'start' else -1)*(20 if y_ == 60 else 42), y_+5, s, a))
b += [T(230, 38, 'Lift', 'middle')]
px = lambda i: 160 + 88*i
b += [T(84, 290, 'target_gripper at each step', **B)]
for y_, s in ((314, '1 open'), (364, '0 closed')): b += [P(f'M{px(0)} {y_}H{px(7)}', LINE, 1), T(px(0)-12, y_+5, s, 'end', fill=GREY)]
b += [P(f'M{px(0)} 314H{px(2)}V364H{px(6)}V314H{px(7)}', BLUE, 3, 'stroke-linejoin="round"')]
for i in range(7): b += N(px(i)+44, 390, i+1)
save('task-target', 840, 414, 'Target and goal in pick_and_place',
     'The target moves through seven steps: above the object, down, close the gripper, lift, above the goal, down, open the gripper. The goal is where the object should end up. The target gripper value is 1 for steps 1, 2 and 7 and 0 for steps 3 to 6.', b)

# 7. website ------------------------------------------------------------------
def button(x, y, w, s): return [R(x, y, w, 26, '#ffffff', f'rx="5" stroke="{GREY}"'), T(x+w/2, y+18, s, 'middle')]
b = [f'<defs><pattern id="g" x="306" y="104" width="14" height="14" patternUnits="userSpaceOnUse"><rect x="1" y="1" width="12" height="12" rx="2" fill="{BLUE}"/></pattern></defs>']
for x_, s in ((20, '1. Pick a run'), (294, '2. See all environments'), (568, '3. Open one')):
    b += [T(x_, 34, s, font_size=15, **B), R(x_, 48, 252, 330, '#ffffff', f'rx="8" stroke="{GREY}"')]
b += [R(21, 49, 250, 74, LBLUE, 'rx="7"')]
for i, (n, s, f, k) in enumerate([('reach-with-filter', 'Running', 0.62, 'Stop'), ('reach-no-filter', 'Queued', 0, 'Cancel'), ('pick-and-place', 'Finished', 1, 'Open')]):
    y = 72 + 80*i
    b += [T(34, y, n, **B), T(34, y+20, s, fill=GREY), R(34, y+32, 224, 6, SOFT, 'rx="3"')]
    if f: b.append(R(34, y+32, 224*f, 6, BLUE, 'rx="3"'))
    b += button(194, y-12, 64, k)
b += button(34, 334, 224, 'Start a new run')
b += [T(308, 72, 'reach-with-filter', **B), T(308, 92, 'Success 91%, violations 4%', fill=GREY), R(306, 104, 224, 210, 'url(#g)')]
tile = lambda c, r, f, e='': R(307+14*c, 105+14*r, 12, 12, f, f'rx="2"{e}')
b += [tile(c, r, RED) for c, r in ((3, 2), (11, 1), (7, 5), (13, 8), (2, 10), (9, 12))]
b += [tile(c, r, '#b4bcc5') for c, r in ((0, 1), (5, 3), (14, 4), (1, 7), (10, 7), (6, 9), (12, 11), (4, 13), (15, 13))]
b += [R(304+14*7, 102+14*5, 18, 18, 'none', f'rx="4" stroke="{INK}" stroke-width="2.5"'), P('M423 181H562', INK, 2, END)]
for x_, f, s in ((308, BLUE, 'Running'), (390, RED, 'Violated'), (470, '#b4bcc5', 'Finished')): b += [R(x_, 341, 12, 12, f, 'rx="2"'), T(x_+17, 352, s)]
b += [R(580, 60, 228, 150, SOFT, 'rx="5"'), T(590, 79, 'Live 3D view', **B),
      P('M590 198H798', GREY, 2), P('M640 196V150L672 118L704 142', BLUE, 11, 'stroke-linecap="round" stroke-linejoin="round"'),
      R(722, 92, 62, 106, LRED, f'rx="31" stroke="{RED}" stroke-width="2" opacity="0.8"'), C(758, 116, 10, GREY), P('M758 138V178', GREY, 18, 'stroke-linecap="round"'), P('M752 142L726 148', GREY, 8, 'stroke-linecap="round"')]
b += [T(580, 236, 'Clearance', **B), P('M580 292H808', GREY, 1.5, 'stroke-dasharray="6 4"'),
      P('M580 254C606 250 622 262 644 264S684 300 704 301S736 268 758 262S792 258 808 260', BLUE, 2), T(580, 310, '0', fill=GREY)]
b += [T(580, 340, 'Distance to human', fill=GREY), T(808, 340, '0.42 m', 'end', **B), T(580, 362, 'Robot speed', fill=GREY), T(808, 362, '0.8 m/s', 'end', **B)]
save('website', 840, 398, 'Sketch of the website',
     'Three screens. A list of runs with their state and buttons to start and stop. A grid with one colored tile per environment of the selected run. One open environment with a live 3D view, a clearance plot and live metrics.', b)

# 8. layers -------------------------------------------------------------------
def block(x, y, w, h, s, kind='own'):
    fill, line, lw = {'own': (LBLUE, BLUE, 1.5), 'ext': (SOFT, GREY, 1.5), 'you': (LBLUE, ORANGE, 3)}[kind]
    lines = s.split('|'); y0 = y + h/2 + 5 - 8.5*(len(lines)-1)
    return [R(x, y, w, h, fill, f'rx="6" stroke="{line}" stroke-width="{lw}"')] + [T(x+w/2, y0+17*i, l, 'middle') for i, l in enumerate(lines) if l]
rows = [
    ('Browser', 'HTML, JavaScript', 'own', ['Run list', 'Environment|grid', 'Live metrics', '#3D view']),
    ('Website server', 'Python, always on', 'own', ['HTTP API', 'Run queue', 'Live data|relay', 'Access token']),
    ('Runner', 'Python', 'own', ['Config check', 'Change|queue', 'Results', 'Live data', 'Viewer']),
    ('Slow loop', 'PyTorch, 100 Hz', 'own', ['*Reset', 'Observe', '*Control', '*Filter', '*Evaluate', '*Zone|behaviors']),
    ('Fast loop', 'Warp, 500 Hz', 'own', ['Joint layer', 'Physics', 'Human', 'Zones', 'Safety|monitor', 'Counters']),
    ('Newton', 'with MuJoCo Warp', 'ext', ['Robot|import', 'Solver', 'Joint drives', 'Inverse|kinematics', 'Operational-|space control', 'Browser|viewer']),
    ('Storage', 'on disk', 'ext', ['=Run folder: CSV, JSON, config, checkpoints', 'MLflow'])]
b, y = [], 22
for i, (n, sub, kind, names) in enumerate(rows):
    if i == 2: b += [R(16, y-4, 808, 4*68+26, '#f6f8fa', f'rx="10" stroke="{GREY}" stroke-width="1.5"'), T(30, y+16, 'Run: one program per config file', **B)]; y += 24
    b += [T(30, y+27, n, font_size=15, **B), T(30, y+46, sub, fill=GREY)]
    w = (640 - 10*(len(names)-1)) / len(names)
    for j, s in enumerate(names): b += block(170 + j*(w+10), y+6, w, 48, s.lstrip('*=#'), {'*': 'you', '=': 'own', '#': 'ext'}.get(s[0], kind))
    y += 68
    if i == 5: y += 12
    if i in (0, 1): y += 4
b += [P(f'M20 {y+4}H820', LINE, 1)]
for lx, k, s in ((60, 'own', 'Written in this project'), (290, 'you', 'You can plug in your own'), (540, 'ext', 'Existing software')): b += block(lx, y+17, 24, 18, '', k) + [T(lx+34, y+31, s)]
save('layers', 840, int(y+50), 'All blocks and their layers',
     'Seven layers from top to bottom: browser, website server, runner, slow loop, fast loop, Newton and storage. Runner, slow loop, fast loop and Newton together form one run program.', b)

# 9. information-flow ---------------------------------------------------------
cx = lambda i: 107 + 161*i
BW = 90
def node(i, y, s, kind='own', h=44): return block(cx(i)-BW/2, y, BW, h, s, kind)
LOOP, IO = dict(stroke=BLUE, w=3, extra='marker-end="url(#b)"'), dict(stroke=INK, w=1.5, extra=END)
def lab(x, y, s, a='start'): return [T(x, y+16*i, l, a, font_size=13) for i, l in enumerate(s.split('|'))]
ya, yb, yc, yh, yr, ys = 214, 340, 478, 566, 660, 750
b = [R(26, 180, 794, 538, '#f6f8fa', f'rx="10" stroke="{GREY}" stroke-width="1.5"'), T(40, 202, 'Run', font_size=15, **B)]
b += [R(50, 296, 758, 102, '#ffffff', f'rx="8" stroke="{LINE}" stroke-width="1.5"'), T(280, 316, 'Slow loop, 100 Hz', **B),
      R(50, 434, 758, 198, '#ffffff', f'rx="8" stroke="{LINE}" stroke-width="1.5"'), T(280, 456, 'Fast loop, 500 Hz', **B)]
b += block(42, 20, 756, 40, 'Browser: run list, environment grid, live metrics, 3D view') + block(42, 106, 756, 40, 'Website server')
# website in and out
b += [P('M171 60V104', **IO), P('M669 106V62', **IO)] + lab(181, 87, 'start, stop, open an environment, edit zones') + lab(659, 87, 'run list, live data, 3D view', 'end')
b += node(0, ya, 'Config|check') + node(1, ya, 'Change|queue') + node(3, ya, 'Live data') + node(4, ya, 'Viewer')
b += [P(f'M{cx(0)} 146V{ya-2}', **IO), P(f'M{cx(1)} 146V{ya-2}', **IO), P(f'M{cx(3)} {ya}V148', **IO), P(f'M{cx(4)} {ya}V148', **IO)]
b += lab(cx(0)+9, 168, 'config file') + lab(cx(1)+9, 168, 'edits, stop, open') + lab(cx(3)-9, 168, 'grid, totals, metrics', 'end') + lab(cx(4)-9, 168, '3D view', 'end')
b += [P(f'M{cx(0)} {ya+44}V294', **IO), P(f'M{cx(1)} {ya+44}V{yb-2}', **IO), P(f'M{cx(3)} 296V{ya+46}', **IO), P(f'M{cx(4)} 296V{ya+46}', **IO)]
b += lab(cx(0)+9, 282, 'settings') + lab(cx(1)+9, 282, 'changes') + lab((cx(3)+cx(4))/2, 282, 'copies of the state', 'middle')
# slow loop, left to right
for i, (s, k) in enumerate((('Evaluate', 'you'), ('Reset', 'you'), ('Observe', 'own'), ('Control', 'you'), ('Filter', 'you'))): b += node(i, yb, s, k)
for i, s in enumerate(('ended', 'new starts', 'observation', 'command')):
    m = (cx(i)+cx(i+1))/2; b += [P(f'M{cx(i)+BW/2+1:g} {yb+22}H{cx(i+1)-BW/2-3:g}', **LOOP)] + lab(m, yb+14, s, 'middle')
# fast loop, right to left
for i, s in enumerate(('Counters', 'Safety|monitor', 'Zones', 'Physics', 'Joint layer')): b += node(i, yc, s)
for i, s in enumerate(('violations', 'clearance', 'robot pose', 'torques')):
    m = (cx(i)+cx(i+1))/2; b += [P(f'M{cx(i+1)-BW/2-1:g} {yc+22}H{cx(i)+BW/2+3:g}', **LOOP)] + lab(m, yc+14, s, 'middle')
b += node(2, yh, 'Human', h=36) + [P(f'M{cx(2)} {yh}V{yc+47}', **LOOP)] + lab(cx(2)+10, 549, 'body position')
b += [P(f'M{cx(1)} {yc+44}V620H{cx(4)}V{yc+47}', **LOOP)] + lab(cx(4)-10, 612, 'next physics step, or brake', 'end')
# between the loops
b += [P(f'M{cx(4)} {yb+44}V{yc-3}', **LOOP), P(f'M{cx(2)} {yc}V{yb+47}', **LOOP), P(f'M{cx(0)} {yc}V{yb+47}', **LOOP)]
b += lab(cx(4)-10, 420, 'safe command', 'end') + lab(cx(2)+10, 420, 'robot, zones; human at 25 Hz') + lab(cx(0)+10, 420, 'state and episode metrics')
# results
b += node(0, yr, 'Results') + [P(f'M{cx(0)-BW/2:g} {yb+22}H38V{yr+22}H{cx(0)-BW/2-2:g}', **IO)] + lab(46, 651, 'finished episodes')
b += block(42, ys, 330, 40, 'Run folder: CSV, JSON, checkpoints') + block(468, ys, 330, 40, 'MLflow', 'ext')
b += [P(f'M{cx(0)} {yr+44}V{ys-2}', **IO), P(f'M{cx(0)+BW/2} {yr+22}H633V{ys-2}', **IO)] + lab(cx(0)+9, 738, 'every episode, checkpoints') + lab(623, 738, 'settings and metrics', 'end')
b += [P(f'M42 {ys+20}H13V126H40', **IO)] + lab(20, 168, 'past runs')
b += [P('M20 808H820', LINE, 1), P('M60 829H92', **LOOP), T(102, 834, 'The loop itself'), P('M232 829H264', **IO), T(274, 834, 'In and out')] + block(382, 820, 24, 18, '', 'you') + [T(416, 834, 'You can plug in your own')] + block(620, 820, 24, 18, '', 'ext') + [T(654, 834, 'Existing software')]
save('information-flow', 840, 854, 'How information flows through the system',
     'From the browser through the website server into a run. Inside the run the slow loop goes from evaluate to reset, observe, control and filter, then passes a command to the fast loop of joint layer, physics, zones, safety monitor and counters. Copies of the state go back to the browser, and finished episodes go to the run folder and MLflow.', b)
