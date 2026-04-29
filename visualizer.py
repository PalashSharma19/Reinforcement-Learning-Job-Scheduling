"""
visualizer.py — Live Side-by-Side Simulation: PPO vs Round Robin
================================================================
Drop this file into your project folder (same folder as environment.py,
baselines.py, and ppo_scheduler.zip) and run:

    pip install pygame
    python visualizer.py

Controls:
    SPACE / [AUTO] button  — Toggle Auto / Manual mode
    [NEXT JOB] button      — In Manual mode: process one job
    F / [FAST] button      — Toggle fast-forward (Auto mode only)
    R                      — Restart simulation
    ESC / Q                — Quit
    Drag window edge       — Resize freely
"""

import pygame
import math
import random
import sys
import numpy as np

# ── Try loading your real project files ─────────────────────────────────────
try:
    from environment import EdgeComputingEnv
    from baselines import RoundRobinScheduler
    from stable_baselines3 import PPO
    ENV_AVAILABLE = True
except ImportError:
    ENV_AVAILABLE = False
    print("[WARN] Could not import environment/baselines/SB3 — running in DEMO mode.")

# ════════════════════════════════════════════════════════════════════════════
#  COLOURS
# ════════════════════════════════════════════════════════════════════════════
BG         = (10,  12,  20)
PANEL_BG   = (16,  20,  36)
PANEL_EDGE = (30,  40,  70)
DIVIDER    = (40,  50,  90)
PPO_ACCENT = (0,   200, 255)
RR_ACCENT  = (255, 100,  60)
WHITE      = (230, 235, 255)
DIM        = (90,  100, 130)
SUCCESS    = (50,  220, 120)
FAIL       = (255,  60,  80)
WARN       = (255, 200,  50)
BTN_BG     = (25,  32,  58)
BTN_HOVER  = (35,  45,  80)

PHASE_COLS = {
    "WARMUP":   (100, 150, 255),
    "NORMAL":   (50,  200, 120),
    "BURST":    (255, 100,  50),
    "RECOVERY": (200, 160,  50),
}
NODE_COLORS = [
    (0,   180, 255),
    (160, 100, 255),
    (0,   220, 160),
    (255, 180,  50),
    (255,  80, 140),
]

FPS = 60

# ════════════════════════════════════════════════════════════════════════════
#  MOCK ENVIRONMENT
# ════════════════════════════════════════════════════════════════════════════
class MockEnv:
    NODE_CAPS = [(100,100,100),(160,80,60),(60,160,80),(80,60,160),(120,120,100)]
    LATENCY   = [[0,10,25,40,15],[10,0,20,35,30],[25,20,0,15,45],[40,35,15,0,25],[15,30,45,25,0]]

    def __init__(self):
        self.reset()

    def reset(self):
        self.step_count  = 0
        self.phase       = "WARMUP"
        self.phase_timer = 0
        self.cpu_load    = [0.0]*5
        self.mem_load    = [0.0]*5
        self.bw_load     = [0.0]*5
        self.queue_len   = [0]*5
        self._new_job()
        return self._obs(), {}

    def _new_job(self):
        jtype = random.choice(["cpu_heavy","memory_heavy","bandwidth_heavy","balanced"])
        if   jtype=="cpu_heavy":       c,m,b = random.randint(25,40),random.randint(5,15),random.randint(5,15)
        elif jtype=="memory_heavy":    c,m,b = random.randint(5,15),random.randint(25,40),random.randint(5,15)
        elif jtype=="bandwidth_heavy": c,m,b = random.randint(5,15),random.randint(5,15),random.randint(25,40)
        else:                          c,m,b = random.randint(10,25),random.randint(10,25),random.randint(10,25)
        dur = random.randint(10,100)
        self.current_job = {"cpu":c,"mem":m,"bw":b,"type":jtype,"duration":dur,"source":random.randint(0,4)}

    def _obs(self):
        obs = []
        for i in range(5): obs.append(self.cpu_load[i])
        for i in range(5): obs.append(self.mem_load[i])
        for i in range(5): obs.append(self.bw_load[i])
        for i in range(5): obs.append(min(self.queue_len[i]/20,1.0))
        j = self.current_job
        obs += [j["cpu"]/40, j["mem"]/40, j["bw"]/40, 0.5]
        src = j["source"]
        for i in range(5): obs.append(self.LATENCY[src][i]/45)
        obs.append({"WARMUP":0,"NORMAL":0,"BURST":1,"RECOVERY":0.5}[self.phase])
        return np.array(obs, dtype=np.float32)

    def step(self, action):
        for i in range(5):
            delta = random.uniform(-0.04, 0.04)
            if i == action: delta += random.uniform(0.03, 0.09)
            self.cpu_load[i] = max(0, min(1, self.cpu_load[i] + delta))
            self.mem_load[i] = max(0, min(1, self.mem_load[i] + random.uniform(-0.03,0.03)))
            self.bw_load[i]  = max(0, min(1, self.bw_load[i]  + random.uniform(-0.03,0.03)))

        self.phase_timer += 1
        if   self.phase=="WARMUP"    and self.step_count > 50:                      self.phase="NORMAL";   self.phase_timer=0
        elif self.phase=="NORMAL"    and self.phase_timer > random.randint(40,100): self.phase="BURST";    self.phase_timer=0
        elif self.phase=="BURST"     and self.phase_timer > random.randint(20,50):  self.phase="RECOVERY"; self.phase_timer=0
        elif self.phase=="RECOVERY"  and self.phase_timer > random.randint(25,60):  self.phase="NORMAL";   self.phase_timer=0

        miss = random.random() < (0.55 if self.phase=="BURST" else 0.28)
        self.step_count += 1
        self._new_job()
        return self._obs(), (5.0 if not miss else -8.0), self.step_count>=500, False, {"miss":miss,"action":action,"job":self.current_job,"phase":self.phase}

# ════════════════════════════════════════════════════════════════════════════
#  BUTTON
# ════════════════════════════════════════════════════════════════════════════
class Button:
    def __init__(self, label, x, y, w, h, accent):
        self.label  = label
        self.rect   = pygame.Rect(x, y, w, h)
        self.accent = accent
        self.active = False   # toggled state (for toggle buttons)

    def reposition(self, x, y, w=None, h=None):
        self.rect.x = x; self.rect.y = y
        if w: self.rect.w = w
        if h: self.rect.h = h

    def draw(self, surf, font, hover=False, active=None):
        state = self.active if active is None else active
        bg    = self.accent if state else (BTN_HOVER if hover else BTN_BG)
        tc    = BG          if state else WHITE
        pygame.draw.rect(surf, bg,         self.rect, border_radius=6)
        pygame.draw.rect(surf, self.accent, self.rect, 1, border_radius=6)
        lbl = font.render(self.label, True, tc)
        surf.blit(lbl, (self.rect.centerx - lbl.get_width()//2,
                        self.rect.centery - lbl.get_height()//2))

    def is_clicked(self, pos):
        return self.rect.collidepoint(pos)

# ════════════════════════════════════════════════════════════════════════════
#  JOB PARTICLE
# ════════════════════════════════════════════════════════════════════════════
class JobParticle:
    def __init__(self, start, end, color, success, duration=1.1):
        self.start = start; self.end = end; self.color = color
        self.success = success; self.t = 0.0; self.duration = duration
        self.alive = True; self.trail = []

    def update(self, dt):
        self.t = min(1.0, self.t + dt / self.duration)
        if self.t >= 1.0: self.alive = False
        px, py = self._pos(self.t)
        self.trail.append((px, py, self.t))
        self.trail = [(x,y,a) for x,y,a in self.trail if self.t-a < 0.35]

    def _pos(self, t):
        x0,y0 = self.start; x1,y1 = self.end
        mx = (x0+x1)/2
        my = min(y0,y1) - 100
        return ((1-t)**2*x0 + 2*(1-t)*t*mx + t**2*x1,
                (1-t)**2*y0 + 2*(1-t)*t*my + t**2*y1)

    def draw(self, surf):
        for x,y,a in self.trail:
            age = self.t - a
            alpha = max(0.0, 1.0 - age/0.35)
            r,g,b = self.color
            pygame.draw.circle(surf, (int(r*alpha),int(g*alpha),int(b*alpha)), (int(x),int(y)), 2)
        px,py = self._pos(self.t)
        col = SUCCESS if self.success else FAIL
        pygame.draw.circle(surf, col,   (int(px),int(py)), 7)
        pygame.draw.circle(surf, WHITE, (int(px),int(py)), 7, 1)

# ════════════════════════════════════════════════════════════════════════════
#  SIDE PANEL
# ════════════════════════════════════════════════════════════════════════════
class SidePanel:
    # Node card dimensions — fixed, independent of window size
    NODE_W = 200
    NODE_H = 138

    def __init__(self, env, scheduler_fn, label, accent):
        self.env          = env
        self.scheduler    = scheduler_fn
        self.label        = label
        self.accent       = accent
        self.jobs_total   = 0
        self.jobs_missed  = 0
        self.jobs_success = 0
        self.comp_times   = []
        self.phase        = "WARMUP"
        self.particles    = []
        self.cpu_loads    = [0.0]*5
        self.mem_loads    = [0.0]*5
        self.bw_loads     = [0.0]*5
        self.queue_lens   = [0.0]*5
        self.node_pos     = []          # set by layout()
        self.done         = False
        self.obs, _       = env.reset()

    def layout(self, px, pw, ph):
        """Recompute node positions whenever window resizes."""
        self.px = px; self.pw = pw; self.ph = ph
        cx = px + pw // 2
        # Place nodes in a wide pentagon — push radius out
        r  = min(pw, ph) * 0.28
        cy = ph * 0.46
        self.node_pos = []
        for i in range(5):
            angle = math.radians(-90 + i * 72)
            self.node_pos.append((cx + r*math.cos(angle), cy + r*math.sin(angle)))

    def step(self, fast=False):
        if self.done: return
        action = self.scheduler(self.obs)
        self.obs, reward, term, trunc, info = self.env.step(action)
        self.done = term or trunc
        miss  = info.get("miss", reward < 0)
        phase = info.get("phase", getattr(self.env,"phase","NORMAL"))
        self.phase = phase if isinstance(phase, str) else ["WARMUP","NORMAL","BURST","RECOVERY"][min(int(phase),3)]

        self.cpu_loads  = [float(self.obs[i])    for i in range(5)]
        self.mem_loads  = [float(self.obs[5+i])  for i in range(5)]
        self.bw_loads   = [float(self.obs[10+i]) for i in range(5)]
        self.queue_lens = [float(self.obs[15+i]) for i in range(5)]

        self.jobs_total += 1
        if miss: self.jobs_missed  += 1
        else:    self.jobs_success += 1; self.comp_times.append(random.uniform(60,160))

        job = info.get("job", {})
        src = job.get("source", 0) if isinstance(job, dict) else 0
        src = max(0, min(4, src))
        spd = 0.35 if fast else 1.1
        self.particles.append(JobParticle(self.node_pos[src], self.node_pos[action], NODE_COLORS[action], not miss, spd))

    def update_particles(self, dt):
        for p in self.particles: p.update(dt)
        self.particles = [p for p in self.particles if p.alive][-80:]

    # ── Drawing ──────────────────────────────────────────────────────────────
    def draw(self, surf, fonts):
        font_lg, font_md, font_sm, font_xs = fonts
        pw, ph = self.pw, self.ph

        # Panel bg
        pygame.draw.rect(surf, PANEL_BG, (self.px, 0, pw, ph))

        # Header
        pygame.draw.rect(surf, self.accent, (self.px, 0, pw, 50))
        lbl = font_lg.render(self.label, True, BG)
        surf.blit(lbl, (self.px + pw//2 - lbl.get_width()//2, 13))

        # Phase badge
        pcol = PHASE_COLS.get(self.phase, DIM)
        ph_s = font_sm.render(f"● {self.phase}", True, pcol)
        surf.blit(ph_s, (self.px + 14, 56))

        # Particles
        for p in self.particles: p.draw(surf)

        # Nodes
        for i,(nx,ny) in enumerate(self.node_pos):
            self._draw_node(surf, i, nx, ny, fonts)

        # Metrics
        self._draw_metrics(surf, ph, fonts)

    def _draw_node(self, surf, i, cx, cy, fonts):
        _, font_md, font_sm, font_xs = fonts
        nw, nh = self.NODE_W, self.NODE_H
        rect = pygame.Rect(int(cx - nw//2), int(cy - nh//2), nw, nh)

        pygame.draw.rect(surf, (20,25,45),    rect, border_radius=10)
        pygame.draw.rect(surf, NODE_COLORS[i], rect, 2, border_radius=10)

        lbl  = font_sm.render(f"NODE {i}", True, NODE_COLORS[i])
        surf.blit(lbl, (rect.x + 8, rect.y + 6))

        ql   = int(self.queue_lens[i] * 20)
        qcol = FAIL if ql>15 else WARN if ql>10 else SUCCESS
        qb   = font_xs.render(f"Q:{ql}", True, qcol)
        surf.blit(qb, (rect.right - qb.get_width() - 8, rect.y + 6))

        bar_x  = rect.x + 8
        bar_w  = nw - 16
        bar_h  = 11
        labels = ["CPU","MEM","BW "]
        vals   = [self.cpu_loads[i], self.mem_loads[i], self.bw_loads[i]]
        bcols  = [PPO_ACCENT if self.accent==PPO_ACCENT else RR_ACCENT, (100,180,255), (180,130,255)]

        for j,(ln,val,bc) in enumerate(zip(labels,vals,bcols)):
            by = rect.y + 28 + j*32
            surf.blit(font_xs.render(ln, True, DIM), (bar_x, by+1))
            track = pygame.Rect(bar_x+30, by, bar_w-30, bar_h)
            pygame.draw.rect(surf, (30,35,60), track, border_radius=4)
            fw = int((bar_w-30) * val)
            if fw > 0:
                fc = FAIL if val>0.9 else WARN if val>0.75 else bc
                pygame.draw.rect(surf, fc, pygame.Rect(bar_x+30, by, fw, bar_h), border_radius=4)
            if val > 0.9:
                surf.blit(font_xs.render("!", True, FAIL), (rect.right-16, by))

        if any(v>0.9 for v in vals):
            glow = pygame.Surface((nw+14, nh+14), pygame.SRCALPHA)
            pygame.draw.rect(glow, (*FAIL,40), (0,0,nw+14,nh+14), border_radius=12)
            surf.blit(glow, (rect.x-7, rect.y-7))

    def _draw_metrics(self, surf, ph, fonts):
        _, font_md, font_sm, font_xs = fonts
        mh  = 195
        my  = ph - mh - 36   # leave room for bottom hint bar
        mx  = self.px + 10
        mw  = self.pw - 20

        pygame.draw.rect(surf, (14,18,32), (mx, my, mw, mh), border_radius=8)
        pygame.draw.rect(surf, self.accent, (mx, my, mw, mh), 1, border_radius=8)

        miss_rate = (self.jobs_missed / self.jobs_total * 100) if self.jobs_total else 0
        avg_ct    = (sum(self.comp_times)/len(self.comp_times)) if self.comp_times else 0

        surf.blit(font_sm.render("LIVE METRICS", True, self.accent), (mx+10, my+8))

        rows = [
            ("Jobs Processed",  str(self.jobs_total),  WHITE),
            ("Completed",       str(self.jobs_success), SUCCESS),
            ("Missed Deadline", str(self.jobs_missed),  FAIL),
            ("Miss Rate",       f"{miss_rate:.1f}%",    FAIL if miss_rate>50 else WARN if miss_rate>30 else SUCCESS),
            ("Avg Completion",  f"{avg_ct:.0f} ms" if avg_ct else "—", WHITE),
        ]
        for k,(lb,vl,col) in enumerate(rows):
            ry = my + 32 + k*30
            surf.blit(font_xs.render(lb, True, DIM),  (mx+12, ry))
            vt = font_sm.render(vl, True, col)
            surf.blit(vt, (mx+mw - vt.get_width()-12, ry))
            if k < len(rows)-1:
                pygame.draw.line(surf, PANEL_EDGE, (mx+10,ry+23),(mx+mw-10,ry+23))

# ════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════════════
def make_envs():
    if ENV_AVAILABLE:
        try:
            ep = EdgeComputingEnv(); er = EdgeComputingEnv()
            model = PPO.load("ppo_scheduler")
            rr    = RoundRobinScheduler()
            ppo_fn = lambda obs: int(model.predict(obs, deterministic=True)[0])
            rr_fn  = lambda obs: rr.schedule(obs)
            print("[OK] Loaded real PPO model.")
            return ep, er, ppo_fn, rr_fn
        except Exception as e:
            print(f"[WARN] {e} — using mock.")
    ep = MockEnv(); er = MockEnv()
    rrc = [0]
    rr_fn  = lambda obs: (rrc.__setitem__(0, rrc[0]+1), rrc[0] % 5)[1]
    ppo_fn = lambda obs: int(np.argmin(obs[0:5]))
    return ep, er, ppo_fn, rr_fn

def draw_bottom_bar(surf, W, H, fonts, mode_auto, fast, ppo, rr, buttons, mouse_pos):
    _, font_md, font_sm, font_xs = fonts

    # Hint bar bg
    pygame.draw.rect(surf, (14,18,30), (0, H-34, W, 34))
    pygame.draw.line(surf, DIVIDER, (0,H-34),(W,H-34),1)

    hints = "[SPACE] Toggle Mode    [F] Fast-fwd    [R] Restart    [ESC] Quit"
    ht = font_xs.render(hints, True, DIM)
    surf.blit(ht, (W//2 - ht.get_width()//2, H-22))

    # Draw buttons
    for btn in buttons:
        hover = btn.rect.collidepoint(mouse_pos)
        if btn.label in ("AUTO","MANUAL"):
            active = (btn.label=="AUTO") == mode_auto
        elif btn.label == "FAST":
            active = fast
        else:
            active = False
        btn.draw(surf, font_sm, hover, active)

    # Comparison banner
    if ppo.jobs_total>0 and rr.jobs_total>0:
        pm = ppo.jobs_missed/ppo.jobs_total*100
        rm = rr.jobs_missed /rr.jobs_total *100
        diff = rm - pm
        if diff>0:
            msg = f"PPO missing {diff:.1f}% fewer deadlines than Round Robin"
            col = SUCCESS
        else:
            msg = f"Round Robin currently ahead by {abs(diff):.1f}%"
            col = WARN
        bt = font_xs.render(msg, True, col)
        surf.blit(bt, (W//2 - bt.get_width()//2, H-52))

# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    pygame.init()
    screen = pygame.display.set_mode((1400, 860), pygame.RESIZABLE)
    pygame.display.set_caption("RL Job Scheduler — PPO vs Round Robin")
    clock  = pygame.time.Clock()

    def make_fonts():
        try:
            return (
                pygame.font.SysFont("Courier New", 22, bold=True),
                pygame.font.SysFont("Courier New", 17, bold=True),
                pygame.font.SysFont("Courier New", 14),
                pygame.font.SysFont("Courier New", 12),
            )
        except:
            return (pygame.font.SysFont(None,24),pygame.font.SysFont(None,19),
                    pygame.font.SysFont(None,15),pygame.font.SysFont(None,13))

    fonts = make_fonts()

    def build_panels():
        ep, er, ppo_fn, rr_fn = make_envs()
        pp = SidePanel(ep, ppo_fn, "PPO AGENT",   PPO_ACCENT)
        rp = SidePanel(er, rr_fn,  "ROUND ROBIN", RR_ACCENT)
        return pp, rp

    ppo_panel, rr_panel = build_panels()

    def do_layout():
        W,H    = screen.get_size()
        DIVW   = 6
        PW     = (W - DIVW) // 2
        PH     = H - 34      # leave 34px for bottom bar
        ppo_panel.layout(0,      PW, PH)
        rr_panel.layout(PW+DIVW, PW, PH)
        return W, H, PW

    W,H,PW = do_layout()

    # ── Buttons (repositioned on resize) ────────────────────────────────────
    BW, BH = 90, 28
    btn_auto   = Button("AUTO",     0, 0, BW,   BH, PPO_ACCENT)
    btn_manual = Button("MANUAL",   0, 0, BW,   BH, RR_ACCENT)
    btn_fast   = Button("FAST",     0, 0, BW-10,BH, WARN)
    btn_next   = Button("NEXT JOB", 0, 0, 110,  BH, SUCCESS)

    def reposition_buttons():
        W,H = screen.get_size()
        by  = H - 31
        btn_auto.reposition(W//2-200, by)
        btn_manual.reposition(W//2-100, by)
        btn_fast.reposition(W//2+10,  by)
        btn_next.reposition(W//2+110, by)

    reposition_buttons()
    buttons = [btn_auto, btn_manual, btn_fast, btn_next]

    # ── State ────────────────────────────────────────────────────────────────
    mode_auto    = True    # True=auto, False=manual
    fast         = False
    step_timer   = 0.0
    STEP_NORMAL  = 0.55    # seconds between auto steps (slow)
    STEP_FAST    = 0.10

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        W,H = screen.get_size()
        mouse = pygame.mouse.get_pos()

        # ── Events ───────────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.VIDEORESIZE:
                W,H,PW = do_layout()
                reposition_buttons()

            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    mode_auto = not mode_auto
                elif event.key == pygame.K_f:
                    if mode_auto: fast = not fast
                elif event.key == pygame.K_r:
                    ppo_panel, rr_panel = build_panels()
                    W,H,PW = do_layout(); reposition_buttons()
                    step_timer=0; fast=False; mode_auto=True
                elif event.key == pygame.K_n:
                    if not mode_auto:
                        ppo_panel.step(); rr_panel.step()

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button==1:
                if btn_auto.is_clicked(mouse):
                    mode_auto = True
                elif btn_manual.is_clicked(mouse):
                    mode_auto = False
                elif btn_fast.is_clicked(mouse) and mode_auto:
                    fast = not fast
                elif btn_next.is_clicked(mouse) and not mode_auto:
                    ppo_panel.step(); rr_panel.step()

        # ── Simulation ───────────────────────────────────────────────────────
        if mode_auto:
            step_timer += dt
            interval = STEP_FAST if fast else STEP_NORMAL
            if step_timer >= interval:
                step_timer = 0
                ppo_panel.step(fast); rr_panel.step(fast)

        ppo_panel.update_particles(dt)
        rr_panel.update_particles(dt)

        # Auto-restart when episode ends
        if ppo_panel.done and rr_panel.done:
            ppo_panel, rr_panel = build_panels()
            W,H,PW = do_layout(); reposition_buttons()
            step_timer=0

        # ── Draw ─────────────────────────────────────────────────────────────
        screen.fill(BG)
        PH = H - 34
        ppo_panel.draw(screen, fonts)
        rr_panel.draw(screen, fonts)

        # Centre divider
        DIVW = 6
        PW   = (W - DIVW)//2
        pygame.draw.rect(screen, DIVIDER, (PW, 0, DIVW, PH))

        # Bottom bar + buttons
        draw_bottom_bar(screen, W, H, fonts, mode_auto, fast, ppo_panel, rr_panel, buttons, mouse)

        # Mode indicator
        _, _, font_sm, font_xs = fonts
        if not mode_auto:
            mi = font_sm.render("MANUAL MODE — click NEXT JOB to process one step", True, SUCCESS)
            screen.blit(mi, (W//2 - mi.get_width()//2, H-54))
        elif fast:
            ff = font_sm.render(">> FAST FORWARD", True, WARN)
            screen.blit(ff, (W//2 - ff.get_width()//2, 54))

        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()