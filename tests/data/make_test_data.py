"""Regenerate the synthetic test frame used by the detector tests.

    python -m tests.data.make_test_data
"""
from pathlib import Path

import cv2

from app.training.scenario_generator import SCENARIOS, SyntheticWorld

OUT = Path(__file__).parent


def main() -> None:
    w = SyntheticWorld(SCENARIOS["lag_pursuit"], student_error=0.0, seed=7)
    for _ in range(45):          # 3 s into the scenario: target clearly visible
        w.step(1 / 15)
    img, truth = w.render()
    cv2.imwrite(str(OUT / "synthetic_frame.png"), img)
    (OUT / "synthetic_frame_bbox.txt").write_text(",".join(f"{v:.1f}" for v in truth.target_bbox))
    print("bbox", truth.target_bbox)


if __name__ == "__main__":
    main()
