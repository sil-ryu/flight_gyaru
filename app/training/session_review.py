"""Post-session summaries: tracking quality, maneuver progress and coaching points."""
from __future__ import annotations

from collections import Counter
from typing import Optional

from app.gunnery.training import analyze_burst
from app.storage.session_store import SessionStore


def _durations(obs: list[dict]) -> list[float]:
    """Time each observation 'covers' (gap to the next one, capped to ignore pauses)."""
    out = []
    for i, o in enumerate(obs):
        nxt = obs[i + 1]["t"] if i + 1 < len(obs) else o["t"] + 0.2
        out.append(max(0.0, min(1.0, nxt - o["t"])))
    return out


def _fact(o: dict, name: str):
    f = o["facts"].get(name)
    if not f or f.get("provenance") == "unavailable":
        return None
    return f


def summarize_observations(obs: list[dict], events: list[dict]) -> dict:
    if not obs:
        return {"duration_s": 0.0, "observations": 0, "points": ["No observations were recorded."]}
    dur = _durations(obs)
    total = sum(dur) or 1e-9
    tracked_t = 0.0
    conf_sum = 0.0
    losses = 0
    prev_tracked = False
    state_t: Counter = Counter()
    trail_t = 0.0
    lead_attempt_t = 0.0
    for o, d in zip(obs, dur):
        state_t[o["state"]] += d
        tr = _fact(o, "target_tracked")
        is_tr = bool(tr and tr["value"])
        if is_tr:
            tracked_t += d
            conf_sum += tr["confidence"] * d
        if prev_tracked and not is_tr:
            losses += 1
        prev_tracked = is_tr
        lead = _fact(o, "aim_lead_error")
        if o["maneuver"] in ("lead_pursuit", "boom_and_zoom") and o["state"] in ("EXECUTION", "ADAPTATION"):
            lead_attempt_t += d
            if lead and lead["value"] < -0.01:
                trail_t += d

    summary: dict = {
        "duration_s": round(obs[-1]["t"] - obs[0]["t"], 1),
        "observations": len(obs),
        "tracking": {
            "time_tracked_frac": round(tracked_t / total, 3),
            "mean_track_confidence": round(conf_sum / tracked_t, 3) if tracked_t else None,
            "track_losses": losses,
        },
        "maneuver_time_s": {k: round(v, 1) for k, v in state_t.items()},
        "uncertain_frac": round(state_t.get("UNCERTAIN", 0.0) / total, 3),
    }

    # Ground-truth evaluation (simulation only).
    evals = [(o["eval"], d) for o, d in zip(obs, dur) if o.get("eval")]
    if evals:
        vis = [(e, d) for e, d in evals if e.get("target_visible")]
        vt = sum(d for _, d in vis) or 1e-9
        ious = [e["iou"] for e, _ in vis if e.get("iou") is not None]
        errs = [e["center_err_px"] for e, _ in vis if e.get("center_err_px") is not None]
        summary["ground_truth"] = {
            "note": "simulation only: perception compared with simulator truth",
            "target_visible_frac": round(vt / total, 3),
            "detection_recall": round(sum(d for e, d in vis if e["detected"]) / vt, 3) if vis else None,
            "tracking_recall": round(sum(d for e, d in vis if e["tracked"]) / vt, 3) if vis else None,
            "mean_iou": round(sum(ious) / len(ious), 3) if ious else None,
            "mean_center_error_px": round(sum(errs) / len(errs), 1) if errs else None,
            "false_detections_per_obs": round(sum(e.get("false_detections", 0) for e, _ in evals) / len(evals), 3),
        }

    ev_kinds = Counter(e["kind"] for e in events)
    rec_counts = Counter(e["payload"]["rule_id"] for e in events if e["kind"] == "recommendation" and e["payload"])
    completes = sum(1 for e in events if e["kind"] == "maneuver_state" and e["payload"]
                    and e["payload"].get("state") == "COMPLETE")
    recoveries = sum(1 for e in events if e["kind"] == "maneuver_state" and e["payload"]
                     and e["payload"].get("state") == "RECOVERY")
    summary["maneuver_completions"] = completes
    summary["recoveries"] = recoveries
    summary["recommendations"] = dict(rec_counts)
    bursts = [analyze_burst(e["payload"] or {}) for e in events if e["kind"] == "burst"]
    summary["bursts"] = {"count": len(bursts), "verdicts": dict(Counter(b.verdict for b in bursts)),
                         "notes": [b.message for b in bursts[:10]]}
    summary["markers"] = dict(ev_kinds)

    points: list[str] = []
    tq = summary["tracking"]
    if tq["time_tracked_frac"] < 0.3 and summary["maneuver_time_s"]:
        points.append("A target was tracked only {:.0%} of the time: guidance was limited. If a target was visible, "
                      "check the detector (a trained model gives far better results than the heuristic)."
                      .format(tq["time_tracked_frac"]))
    if summary["uncertain_frac"] > 0.3:
        points.append("Guidance was suspended (UNCERTAIN) {:.0%} of the time because required observations were "
                      "missing -- calibrate the HUD regions or check capture.".format(summary["uncertain_frac"]))
    if lead_attempt_t > 2.0 and trail_t / lead_attempt_t > 0.3:
        points.append("During lead attempts your aim trailed the target {:.0%} of the time: shots would pass behind. "
                      "Practise pulling the aim ahead of the target's motion.".format(trail_t / lead_attempt_t))
    if rec_counts.get("speed_low"):
        points.append(f"Speed fell below your safe minimum {rec_counts['speed_low']} time(s). Watch the speed trend "
                      "and unload earlier.")
    if rec_counts.get("losing_speed"):
        points.append(f"Rapid speed loss was flagged {rec_counts['losing_speed']} time(s): ease the pull when turning.")
    if rec_counts.get("overshoot"):
        points.append(f"Overshoot risk was flagged {rec_counts['overshoot']} time(s): reduce closure before pulling lead.")
    if recoveries:
        points.append(f"The maneuver entered RECOVERY {recoveries} time(s).")
    if completes:
        points.append(f"Maneuver completed {completes} time(s).")
    if tq["track_losses"] > 3:
        points.append(f"The target track was lost {tq['track_losses']} times.")
    gt = summary.get("ground_truth")
    if gt and gt.get("detection_recall") is not None:
        points.append("Simulation check: the detector found the visible target {:.0%} of the time and the tracker "
                      "followed it {:.0%} of the time.".format(gt["detection_recall"], gt["tracking_recall"] or 0))
    if not points:
        points.append("No notable issues detected in this session.")
    summary["points"] = points
    return summary


def summarize_session(store: SessionStore, session_id: int) -> Optional[dict]:
    s = store.get_session(session_id)
    if s is None:
        return None
    summary = summarize_observations(store.observations(session_id), store.events(session_id))
    summary["session_id"] = session_id
    summary["source_kind"] = s["source_kind"]
    summary["scenario"] = s["scenario"]
    summary["frames_recorded"] = len(store.frames(session_id))
    return summary
