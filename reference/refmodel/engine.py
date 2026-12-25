"""每季結算。

這是驗證用的參考實作，重點是正確與可檢查，不是速度。
所有狀態陣列的第一維是「批次」：一列是一局。前瞻預估、類玩家的試算、
上萬局的批次驗證，都是把多列放在一起算。

每季十二步的對應（依技術架構規劃稿）：
 1 世界慢變數      慢層存量每四季推進一次
 2 市場結算        重算全部輔助變數（價格是輔助變數）
 3 行動者決策      系統控制的國家以短期前瞻選擇行動（可改為與玩家同步）
 4 事件            依狀態算發生率、抽樣；有預警的事件延後發生
 5 跨國流動        衝擊沿流動網路多輪傳播
 6 觀測            各國更新對不公開假設的判斷
 7 玩家決策        由呼叫端傳入
 8 制度            行動依路線通過、修正或卡關；每個國家都走這一步
 9 物質層          一季切成三個小步，推進快層存量
10 社會反應        與第 9 步在同一批小步中計算，先後由關係的層級決定
11 回寫世界        中層存量每季推進一次，再重算輔助變數
12 紀錄與判定      更新體制狀態，季別加一
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, fields

import numpy as np

from . import rng
from .compile import KIND_AUX, Group, Model

_MAX_SLOTS = 16


@dataclass
class Config:
    substeps: int = 3  # 一季切成幾個小步
    lookahead: int = 2  # 類玩家往前試算幾季
    consider: int = 6  # 每季每國考慮幾個槓桿
    attention: int = 2  # 每季每國最多採取幾個行動
    min_gain: float = 1e-4  # 預期效益低於此值就不行動
    sync_decisions: bool = False  # True 時系統國家改在第 7 步與玩家同時決定
    shock_decay: float = 0.7  # 事件對輔助變數的衝擊，每季衰減的比率
    pressure_decay: float = 0.7  # 子系統壓力每季保留的比率
    max_rows: int = 512  # 類玩家試算時，一次最多同時算幾列


@dataclass
class State:
    t: int
    seed: np.ndarray  # (B,)
    X: np.ndarray  # (B, N) 變數值
    S: np.ndarray  # (B, N) 尚未消退的事件衝擊
    D: np.ndarray  # (B, 延遲邊數) 延遲中的效果
    U: np.ndarray  # (B, 籌碼折舊邊數) 累積使用量
    H: np.ndarray  # (B, 遲滯邊數) 開關狀態
    assum: np.ndarray  # (B, A+1) 本局的世界假設，第 0 欄恆為 1
    belief: np.ndarray  # (B, C, A+1) 各國對世界假設的判斷
    regime: np.ndarray  # (B,) 體制狀態
    pressure: np.ndarray  # (B, 子系統數)
    pending: np.ndarray  # (W, B, 事件數) 已抽出、尚未發生的事件
    conf: np.ndarray  # (B, 槓桿數) 各槓桿的經驗權重
    last_rec: np.ndarray  # (B, Cs, 行動數) 上一季採取的槓桿
    last_ok: np.ndarray
    last_pred: np.ndarray  # (B, Cs) 上一季預期的效益
    last_util: np.ndarray  # (B, Cs) 上一季決策時的效益

    @property
    def B(self) -> int:
        return self.X.shape[0]

    def copy(self) -> "State":
        return State(**{f.name: (getattr(self, f.name).copy() if f.name != "t" else self.t) for f in fields(self)})

    def expand(self, rep: int, rows=slice(None)) -> "State":
        """取出指定的列，每一列複製 rep 次，供前瞻與試算使用。"""
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "t":
                out[f.name] = v
            elif f.name == "pending":
                out[f.name] = np.repeat(v[:, rows], rep, axis=1)
            else:
                out[f.name] = np.repeat(v[rows], rep, axis=0)
        return State(**out)


@dataclass
class Result:
    hist: np.ndarray  # (季數+1, B, N)
    logs: list[dict] = field(default_factory=list)
    attribution: list[np.ndarray] = field(default_factory=list)

    def digest(self) -> str:
        """整局結果的指紋，用來比對兩次執行或兩種實作是否一致。"""
        return hashlib.sha256(np.ascontiguousarray(self.hist, dtype=np.float64).tobytes()).hexdigest()


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class Engine:
    def __init__(self, model: Model, config: Config | None = None):
        self.m = model
        self.cfg = config or Config()
        m = model
        self._sysc = np.nonzero(m.is_system)[0]
        self._is_aux = m.kind == KIND_AUX
        self._noisy = [bool((m.noise[g.tg] > 0).any()) for g in m.stock_groups]
        self._sub_onehot = np.zeros((len(m.ev_names), len(m.subsystems)))
        self._sub_onehot[np.arange(len(m.ev_names)), m.ev_sub] = 1.0
        self._warn_levels = np.unique(m.ev_warn) if len(m.ev_names) else np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------ 開局
    def init_state(self, seeds, scenario: str | None = None) -> State:
        m = self.m
        seed = np.atleast_1d(np.asarray(seeds, dtype=np.uint64))
        B, N, C = len(seed), m.n_var, len(m.countries)
        X = np.tile(m.init, (B, 1))
        scenarios = m.pack.scenarios
        sc = next((s for s in scenarios if s["id"] == scenario), scenarios[0]) if scenario else scenarios[0]
        for key, val in sc["init"].items():
            vid, _, country = key.partition("@")
            for (v, c), i in m.index.items():
                if v == vid and (not country or (c >= 0 and m.countries[c] == country)):
                    X[:, i] = val
        A = len(m.as_lo)
        assum = np.ones((B, A + 1))
        belief = np.ones((B, C, A + 1))
        if A:
            assum[:, 1:] = m.as_lo + (m.as_hi - m.as_lo) * rng.uniform(seed, rng.STREAM_ASSUMPTION, 0, A)
            mid = 0.5 * (m.as_lo + m.as_hi)
            belief[:, :, 1:] = np.where(m.as_public, assum[:, None, 1:], mid)
        Cs = len(self._sysc)
        slots = self.cfg.attention
        st = State(
            t=0, seed=seed, X=X, S=np.zeros((B, N)),
            D=np.zeros((B, m.n_delay)), U=np.zeros((B, m.n_usage)), H=np.zeros((B, m.n_hyst)),
            assum=assum, belief=belief, regime=np.zeros(B, dtype=np.int64),
            pressure=np.zeros((B, len(m.subsystems))),
            pending=np.zeros((int(m.ev_warn.max()) + 1 if len(m.ev_names) else 1, B, len(m.ev_names))),
            conf=np.ones((B, max(len(m.pol_inst), 1))),
            last_rec=np.full((B, Cs, slots), -1, dtype=np.int64), last_ok=np.zeros((B, Cs, slots), dtype=bool),
            last_pred=np.zeros((B, Cs)), last_util=np.zeros((B, Cs)),
        )
        self._aux_pass(st, 0.0, None)
        for _ in range(len(m.regime_names)):
            self._update_regime(st)
        self._aux_pass(st, 0.0, None)
        return st

    # ------------------------------------------------------------------ 一季
    def step(self, st: State, player=None, *, events: bool = True, noise: bool = True, actors: bool = True,
             log: dict | None = None, contrib: np.ndarray | None = None) -> None:
        m, cfg = self.m, self.cfg
        decide_now = actors and cfg.attention > 0 and len(self._sysc) > 0 and len(m.pol_inst) > 0
        # 1 世界慢變數
        if st.t % 4 == 0:
            self._stock_pass(st, 2, 4.0, noise, 0, contrib)
        # 2 市場結算
        self._aux_pass(st, 0.0, None)
        # 3 行動者決策
        if decide_now and not cfg.sync_decisions:
            self._apply(st, self._decide(st), log, "系統")
        # 4 事件  5 跨國流動
        if events and len(m.ev_names):
            delta = self._events(st, log)
            self._cascade(st, delta)
        # 6 觀測
        if events:
            self._update_beliefs(st)
        # 7 玩家決策  8 制度
        if decide_now and cfg.sync_decisions:
            self._apply(st, self._decide(st), log, "系統")
        if player:
            self._apply(st, self._player_actions(st, player), log, "玩家")
        # 9 物質層  10 社會反應
        dt = 1.0 / cfg.substeps
        keep = (1.0 - cfg.shock_decay) ** dt
        for k in range(cfg.substeps):
            self._aux_pass(st, dt, contrib)
            self._stock_pass(st, 0, dt, noise, 1 + k, contrib)
            st.S *= keep
        # 11 回寫世界
        self._stock_pass(st, 1, 1.0, noise, 1 + cfg.substeps, contrib)
        self._aux_pass(st, 0.0, None)
        # 12 紀錄與判定
        self._update_regime(st)
        st.t += 1

    def run(self, st: State, quarters: int, player=None, attribution: bool = False) -> Result:
        """連續推進多季。player 可以是 {季別: [(槓桿代號, 幾格)]}，或一個吃 State 回傳行動的函式。"""
        res = Result(hist=None)
        hist = [st.X.copy()]
        for _ in range(quarters):
            dec = player(st) if callable(player) else (player or {}).get(st.t)
            log: dict = {"t": st.t}
            contrib = np.zeros((st.B, self.m.n_edge)) if attribution else None
            self.step(st, dec, log=log, contrib=contrib)
            hist.append(st.X.copy())
            res.logs.append(log)
            if attribution:
                res.attribution.append(contrib[0].astype(np.float32))
        res.hist = np.stack(hist)
        return res

    def forecast(self, st: State, paths: int, horizon: int, actors: bool = True) -> np.ndarray:
        """前瞻預估：由目前狀態分出多條路徑，各用不同的未來骰子。回傳 (horizon+1, paths, N)。"""
        if st.B != 1:
            raise ValueError("前瞻預估一次只接受一局")
        sf = st.expand(paths)
        with np.errstate(over="ignore"):
            sf.seed = rng.mix64(st.seed + np.uint64(st.t + 1)) ^ rng.derive_seeds(int(st.seed[0]), paths)
        return self.run(sf, horizon, player=None).hist if actors else self._run_plain(sf, horizon)

    def _run_plain(self, st: State, quarters: int) -> np.ndarray:
        hist = [st.X.copy()]
        for _ in range(quarters):
            self.step(st, actors=False)
            hist.append(st.X.copy())
        return np.stack(hist)

    # ------------------------------------------------------------------ 關係計算
    def _eval(self, g: Group, st: State, dt: float, contrib):
        """算出一組實例邊的效果，回傳各終點的相加項與相乘項。"""
        m = self.m
        B, n = st.B, g.stop - g.start
        A = np.zeros((B, len(g.tg)))
        M = np.ones((B, len(g.tg)))
        if n == 0:
            return A, M
        s = slice(g.start, g.stop)
        X = st.X
        src = m.e_src[s]
        u = (X[:, src] - m.ref[src]) / m.scale[src]
        f = u.copy() if g.by_shape else u
        p1, p2, p3 = m.e_p1[s], m.e_p2[s], m.e_p3[s]
        for code, pos in g.by_shape.items():
            up, a, b = u[:, pos], p1[pos], p2[pos]
            if code == 1:  # 報酬遞減
                f[:, pos] = np.sign(up) * (1.0 - np.exp(-a * np.abs(up))) / a
            elif code == 2:  # 門檻；below 為真時，低於門檻才生效
                below = p3[pos] > 0
                z = np.where(below, b * (a - up), b * (up - a))
                z0 = np.where(below, b * a, -b * a)
                f[:, pos] = _sigmoid(z) - _sigmoid(z0)
            elif code == 3:  # 報酬遞增，設上限避免發散
                f[:, pos] = np.sign(up) * np.minimum(b, np.expm1(np.minimum(a * np.abs(up), 50.0)) / a)
            elif code == 4:  # 籌碼折舊：用得越多，效果越差；不用時慢慢回復
                cols = m.e_ucol[s][pos]
                usage = st.U[:, cols]
                f[:, pos] = up / (1.0 + usage / a)
                if dt > 0:
                    st.U[:, cols] = np.maximum(0.0, usage + (np.maximum(up, 0.0) - b * usage) * dt)
            elif code == 5:  # 遲滯：越過去程門檻才打開，退到回程門檻以下才關閉
                cols = m.e_hcol[s][pos]
                h = np.where(up > a, 1.0, np.where(up < b, 0.0, st.H[:, cols]))
                if dt > 0:
                    st.H[:, cols] = h
                f[:, pos] = h
        ge = m.e_gain[s] * st.assum[:, m.e_aidx[s]]
        if m.e_regm.shape[1] > 1:
            ge = ge * m.e_regm[s][:, st.regime].T
        if len(g.mod):
            mi = m.e_mod_i[s][g.mod]
            ge[:, g.mod] *= np.maximum(0.0, 1.0 + m.e_mod_g[s][g.mod] * (X[:, mi] - m.ref[mi]) / m.scale[mi])
        if len(g.cond):
            xv = X[:, m.e_cond_i[s][g.cond]]
            ge[:, g.cond] *= np.where(m.e_cond_op[s][g.cond] > 0, xv > m.e_cond_v[s][g.cond],
                                      xv < m.e_cond_v[s][g.cond])
        e = ge * f
        if len(g.delayed):
            cols = m.e_dcol[s][g.delayed]
            old = st.D[:, cols].copy()
            if dt > 0:
                st.D[:, cols] = old + (e[:, g.delayed] - old) * np.minimum(1.0, dt / m.e_tau[s][g.delayed])
            e[:, g.delayed] = old
        if contrib is not None and dt > 0:
            contrib[:, s] += e * dt
        if g.n_add:
            A[:, g.add_pos] = np.add.reduceat(e[:, :g.n_add], g.add_starts, axis=1)
        if n > g.n_add:
            M[:, g.mul_pos] = np.multiply.reduceat(np.maximum(0.0, 1.0 + e[:, g.n_add:]), g.mul_starts, axis=1)
        return A, M

    def _aux_pass(self, st: State, dt: float, contrib) -> None:
        m = self.m
        for g in m.aux_groups:
            A, M = self._eval(g, st, dt, contrib)
            tg = g.tg
            st.X[:, tg] = np.clip((m.ref[tg] + m.scale[tg] * A + st.S[:, tg]) * M, m.vmin[tg], m.vmax[tg])

    def _stock_pass(self, st: State, tier: int, dt: float, noise: bool, key: int, contrib) -> None:
        m = self.m
        g = m.stock_groups[tier]
        tg = g.tg
        if len(tg) == 0:
            return
        A, M = self._eval(g, st, dt, contrib)
        x = st.X[:, tg]
        dx = (m.scale[tg] * A * M - m.decay[tg] * (x - m.ref[tg]) + m.trend[tg]) * dt
        if noise and self._noisy[tier]:
            z = rng.normal(st.seed, rng.STREAM_NOISE_A, rng.STREAM_NOISE_B, st.t * 8 + key, len(tg),
                           offset=tier * 10_000_000)
            dx += m.noise[tg] * m.scale[tg] * np.sqrt(dt) * z
        st.X[:, tg] = np.clip(x + dx, m.vmin[tg], m.vmax[tg])

    # ------------------------------------------------------------------ 事件
    def _deposit(self, st: State, idx: np.ndarray, vals: np.ndarray) -> None:
        """把衝擊加到變數上：存量直接改值，輔助變數記在衝擊緩衝。"""
        m = self.m
        aux = self._is_aux[idx]
        if aux.any():
            st.S[:, idx[aux]] += vals[:, aux]
        if (~aux).any():
            j = idx[~aux]
            st.X[:, j] = np.clip(st.X[:, j] + vals[:, ~aux], m.vmin[j], m.vmax[j])

    def _events(self, st: State, log) -> np.ndarray:
        m = self.m
        B, Ev, t = st.B, len(m.ev_names), st.t
        u = (st.X - m.ref) / m.scale
        drive = st.pressure @ m.ev_coup.T
        if len(m.drv_ev):
            np.add.at(drive, (slice(None), m.drv_ev), u[:, m.drv_var] * m.drv_gain)
        lam = m.ev_rate * st.assum[:, m.ev_aidx] * np.exp(np.clip(drive, -5.0, 5.0))
        occur = rng.uniform(st.seed, rng.STREAM_EVENT_OCCUR, t, Ev) < 1.0 - np.exp(-lam)
        size = m.ev_xmin * (1.0 - rng.uniform(st.seed, rng.STREAM_EVENT_SIZE, t, Ev)) ** (-1.0 / m.ev_alpha)
        mag = np.minimum(m.ev_cap, size) * occur
        W = st.pending.shape[0]
        for w in self._warn_levels:  # 有預警的事件現在抽出，w 季後才發生
            cols = np.nonzero(m.ev_warn == w)[0]
            st.pending[(t + int(w)) % W][:, cols] += mag[:, cols]
        fire = st.pending[t % W].copy()
        st.pending[t % W] = 0.0
        delta = np.zeros((B, m.n_var))
        if len(m.eff_ev):
            np.add.at(delta, (slice(None), m.eff_var), fire[:, m.eff_ev] * m.eff_gain * m.scale[m.eff_var])
        hit = np.nonzero(delta.any(axis=0))[0]
        if len(hit):
            self._deposit(st, hit, delta[:, hit])
        st.pressure = st.pressure * self.cfg.pressure_decay + fire @ self._sub_onehot
        if log is not None:
            log["事件"] = [(m.ev_names[k], round(float(fire[0, k]), 4)) for k in np.nonzero(fire[0])[0]]
            log["預警"] = [(m.ev_names[k], int((s - t) % W))
                         for s in range(W) if s != t % W for k in np.nonzero(st.pending[s][0])[0]]
        return delta

    def _cascade(self, st: State, delta: np.ndarray) -> None:
        for inst, w, gain, rounds in self.m.cascades:
            ok = inst >= 0
            idx, wv = inst[ok], w[ok][:, ok]
            new = delta[:, idx]
            for _ in range(rounds):
                new = gain * (new @ wv)
                self._deposit(st, idx, new)

    def _update_beliefs(self, st: State) -> None:
        m = self.m
        A, C = len(m.as_lo), len(m.countries)
        if A == 0:
            return
        z = rng.normal(st.seed, rng.STREAM_SIGNAL_A, rng.STREAM_SIGNAL_B, st.t, C * A).reshape(st.B, C, A)
        true = st.assum[:, None, 1:]
        signal = true + z * m.obs_noise[None, :, None] * (m.as_hi - m.as_lo)
        b = st.belief[:, :, 1:]
        b += m.belief_rate[None, :, None] * (signal - b)
        st.belief[:, :, 1:] = np.where(m.as_public, true, np.clip(b, m.as_lo, m.as_hi))

    def _update_regime(self, st: State) -> None:
        m = self.m
        if m.regime_inst < 0:
            return
        R = len(m.regime_names)
        x, r = st.X[:, m.regime_inst], st.regime
        up = (r < R - 1) & (x > m.regime_enter[np.minimum(r + 1, R - 1)])
        down = (r > 0) & (x < m.regime_exit[r]) & ~up
        st.regime = r + up.astype(np.int64) - down.astype(np.int64)

    # ------------------------------------------------------------------ 決策
    def utility(self, st: State, countries: np.ndarray) -> np.ndarray:
        """各國依自己的目標權重算出的效益，形狀 (B, len(countries))。"""
        m = self.m
        return ((st.X - m.ref) / m.scale) @ m.goal_w[countries].T

    def _decide(self, st: State) -> dict:
        """系統控制的國家，各自試算幾個候選行動並選出最好的。

        每個國家看到的世界不同：他國的變數帶觀測誤差，不公開的世界假設用自己的判斷代入。
        """
        m, cfg = self.m, self.cfg
        sysc = self._sysc
        B, N, C, Cs = st.B, m.n_var, len(m.countries), len(sysc)
        bi = np.arange(B)[:, None]
        # 先依上一季的實際結果修正經驗權重
        util_now = self.utility(st, sysc)
        if st.last_ok.any():
            pred = st.last_pred
            known = np.abs(pred) > 1e-9
            ratio = np.clip((util_now - st.last_util) / np.where(known, pred, 1.0), 0.0, 2.0)
            lr = m.learn_rate[sysc][None, :]
            for a in range(st.last_rec.shape[2]):
                rec = np.maximum(st.last_rec[:, :, a], 0)
                old = st.conf[bi, rec]
                st.conf[bi, rec] = np.where(st.last_ok[:, :, a] & known, (1 - lr) * old + lr * ratio, old)
        # 每國隨機注意到其中幾個槓桿
        pc = m.pol_of_country[sysc]
        pmax = pc.shape[1]
        k = min(cfg.consider, pmax)
        r = rng.uniform(st.seed, rng.STREAM_CONSIDER, st.t, C * pmax).reshape(B, C, pmax)[:, sysc]
        pick = np.argsort(-np.where(pc[None] >= 0, r, -1.0), axis=2, kind="stable")[:, :, :k]
        rec = pc[np.arange(Cs)[None, :, None], pick]
        K = 1 + 2 * k
        none = np.full((B, Cs, 1), -1, dtype=np.int64)
        cand_rec = np.concatenate([none, rec, rec], axis=2)
        cand_dir = np.concatenate([np.zeros(1), np.ones(k), -np.ones(k)])[None, None, :]
        valid = cand_rec >= 0
        # 建立試算用的批次：每局 × 每國 × 每個候選；局數多時分塊處理，避免一次占用太多記憶體
        z = rng.normal(st.seed, rng.STREAM_OBS_A, rng.STREAM_OBS_B, st.t, C * N).reshape(B, C, N)[:, sysc]
        other = (m.owner[None, :] >= 0) & (m.owner[None, :] != sysc[:, None])
        pert = z * m.obs_noise[sysc][None, :, None] * m.scale * other
        safe = np.maximum(cand_rec, 0)
        U = np.empty((B, Cs, K))
        chunk = max(1, cfg.max_rows // (Cs * K))
        for lo in range(0, B, chunk):
            rows = slice(lo, min(B, lo + chunk))
            nb = rows.stop - lo
            sl = st.expand(Cs * K, rows)
            Xl = sl.X.reshape(nb, Cs, K, N)
            Xl += pert[rows][:, :, None, :]
            np.clip(Xl, m.vmin, m.vmax, out=Xl)
            inst = m.pol_inst[safe[rows]].ravel()
            Xf = Xl.reshape(nb * Cs * K, N)
            r_all = np.arange(nb * Cs * K)
            Xf[r_all, inst] = np.clip(Xf[r_all, inst] + (m.pol_step[safe[rows]] * cand_dir * valid[rows]).ravel(),
                                      m.vmin[inst], m.vmax[inst])
            sl.X = Xf
            sl.assum = np.repeat(st.belief[rows][:, sysc], K, axis=1).reshape(nb * Cs * K, -1)
            for _ in range(cfg.lookahead):
                self.step(sl, events=False, noise=False, actors=False)
            U[rows] = np.einsum("bckn,cn->bck", ((sl.X - m.ref) / m.scale).reshape(nb, Cs, K, N), m.goal_w[sysc])
        score = np.where(valid, (U - U[:, :, :1]) * st.conf[bi[:, :, None], safe], -np.inf)
        tie = 1e-9 * rng.uniform(st.seed, rng.STREAM_TIEBREAK, st.t, Cs * K).reshape(B, Cs, K)
        order = np.argsort(-(score + tie), axis=2, kind="stable")[:, :, :cfg.attention]
        ch_rec = np.take_along_axis(cand_rec, order, 2)
        ch_score = np.take_along_axis(score, order, 2)
        ch_dir = np.take_along_axis(np.broadcast_to(cand_dir, cand_rec.shape), order, 2)
        ok = ch_score > cfg.min_gain
        st.last_rec, st.last_ok = ch_rec, ok
        st.last_pred = np.where(ok, ch_score, 0.0).sum(axis=2)
        st.last_util = util_now
        return dict(c=sysc, rec=ch_rec, dir=ch_dir, ok=ok)

    def _player_actions(self, st: State, actions) -> dict:
        m = self.m
        c = m.player
        if c < 0:
            raise ValueError("這個資料包沒有玩家國家")
        recs = [m.pol_rec[m.index[(vid, c)]] for vid, _ in actions]
        if any(r < 0 for r in recs):
            raise ValueError("玩家行動必須指向政策槓桿")
        n = len(recs)
        return dict(c=np.array([c]), rec=np.tile(np.array(recs, dtype=np.int64), (st.B, 1, 1)),
                    dir=np.tile(np.array([float(d) for _, d in actions]), (st.B, 1, 1)),
                    ok=np.ones((st.B, 1, n), dtype=bool))

    def _apply(self, st: State, act: dict, log, who: str) -> None:
        """第 8 步制度：依路線決定通過、修正（效果減半）或卡關，再改動政策槓桿。"""
        m = self.m
        c, rec, direction, ok = act["c"], act["rec"], act["dir"], act["ok"]
        B, C = st.B, len(m.countries)
        n = rec.shape[2]
        if n > _MAX_SLOTS:
            raise ValueError(f"每季每國最多 {_MAX_SLOTS} 個行動")
        si = m.support_inst[c]
        sup = np.where(si >= 0, (st.X[:, np.maximum(si, 0)] - m.ref[np.maximum(si, 0)]) / m.scale[np.maximum(si, 0)],
                       0.0)
        safe = np.maximum(rec, 0)
        route = m.pol_route[safe]
        p = np.clip(m.route_base[route] + m.route_slope[route] * sup[:, :, None], 0.0, 1.0)
        offset = 0 if who == "系統" else C * _MAX_SLOTS
        r = rng.uniform(st.seed, rng.STREAM_INSTITUTION, st.t, C * _MAX_SLOTS, offset)
        r = r.reshape(B, C, _MAX_SLOTS)[:, c][:, :, :n]
        factor = np.where(r < p, 1.0, np.where(r < p + m.route_amend[route], 0.5, 0.0)) * ok
        bi = np.arange(B)[:, None]
        for a in range(n):
            inst = m.pol_inst[safe[:, :, a]]
            new = st.X[bi, inst] + direction[:, :, a] * m.pol_step[safe[:, :, a]] * factor[:, :, a]
            st.X[bi, inst] = np.clip(new, m.vmin[inst], m.vmax[inst])
        if log is not None:
            label = {1.0: "通過", 0.5: "修正", 0.0: "卡關"}
            log.setdefault("行動", []).extend(
                (who, m.names[m.pol_inst[rec[0, j, a]]], int(direction[0, j, a]), label[float(factor[0, j, a])])
                for j in range(len(c)) for a in range(n) if ok[0, j, a])


def explain(model: Model, contrib: np.ndarray, target: int, top: int = 5) -> list[tuple[str, str, float]]:
    """回傳本季對某個變數貢獻最大的幾條關係：(關係代號, 起點, 貢獻)。"""
    rels = model.pack.relations
    idx = np.nonzero(model.e_dst == target)[0]
    idx = idx[np.argsort(-np.abs(contrib[idx]))][:top]
    return [(rels[model.e_tmpl[i]]["id"], model.names[model.e_src[i]], float(contrib[i])) for i in idx]
