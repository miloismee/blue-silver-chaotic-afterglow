import type { Landmark, NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { CompassAnchor, DetectionMode, Point2D, PoseEvaluation } from '../types/pose';

export const POSE_LANDMARK = {
  NOSE: 0,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_PINKY: 17,
  RIGHT_PINKY: 18,
  LEFT_INDEX: 19,
  RIGHT_INDEX: 20,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
} as const;

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

function dist2D(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function dist3D(a: Vec3, b: Vec3): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function angle3D(a: Vec3, b: Vec3, c: Vec3): number {
  const abx = a.x - b.x;
  const aby = a.y - b.y;
  const abz = a.z - b.z;
  const cbx = c.x - b.x;
  const cby = c.y - b.y;
  const cbz = c.z - b.z;

  const magAB = Math.hypot(abx, aby, abz);
  const magCB = Math.hypot(cbx, cby, cbz);
  if (magAB < 1e-5 || magCB < 1e-5) return 0;

  const dot = abx * cbx + aby * cby + abz * cbz;
  const cos = Math.max(-1, Math.min(1, dot / (magAB * magCB)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function angle2D(a: Point2D, b: Point2D, c: Point2D): number {
  const abx = a.x - b.x;
  const aby = a.y - b.y;
  const cbx = c.x - b.x;
  const cby = c.y - b.y;

  const magAB = Math.hypot(abx, aby);
  const magCB = Math.hypot(cbx, cby);
  if (magAB < 1e-5 || magCB < 1e-5) return 0;

  const dot = abx * cbx + aby * cby;
  const cos = Math.max(-1, Math.min(1, dot / (magAB * magCB)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function selectPrimaryPoseIndex(landmarksList: NormalizedLandmark[][]): number {
  if (!landmarksList || landmarksList.length <= 1) return 0;
  let bestIdx = 0;
  let bestScore = -1;

  for (let i = 0; i < landmarksList.length; i++) {
    const lms = landmarksList[i];
    if (!lms || lms.length < 25) continue;
    const ls = lms[POSE_LANDMARK.LEFT_SHOULDER];
    const rs = lms[POSE_LANDMARK.RIGHT_SHOULDER];
    const lh = lms[POSE_LANDMARK.LEFT_HIP];
    const rh = lms[POSE_LANDMARK.RIGHT_HIP];

    const shoulderW = dist2D(ls, rs);
    const torsoH = Math.abs((lh.y + rh.y) * 0.5 - (ls.y + rs.y) * 0.5);
    const centerBias = 1 - Math.abs((ls.x + rs.x) * 0.5 - 0.5) * 0.35;
    const score = (shoulderW + torsoH) * centerBias;

    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }
  return bestIdx;
}

export function smoothLandmarks(
  prev: NormalizedLandmark[] | undefined,
  next: NormalizedLandmark[] | undefined,
  alpha = 0.55,
): NormalizedLandmark[] | undefined {
  if (!next || next.length === 0) return undefined;
  if (!prev || prev.length !== next.length) {
    return next.map((p) => ({ ...p }));
  }

  return next.map((n, i) => {
    const p = prev[i];
    return {
      x: p.x + (n.x - p.x) * alpha,
      y: p.y + (n.y - p.y) * alpha,
      z: p.z + (n.z - p.z) * alpha,
      visibility: n.visibility,
    };
  });
}

export const DEFAULT_POSE_EVALUATION: PoseEvaluation = {
  detected: false,
  rawMatch: false,
  stanceActive: false,
  confidence: 0,
  legsVisible: false,
  isWideSquat: false,
  isStrikeArmExtended: false,
  isChamberedArmReady: false,
  strikeSide: null,
  ankleShoulderRatio: 0,
  kneeShoulderRatio: 0,
  avgKneeAngle: 180,
  extendedElbowAngle: 0,
  chamberedElbowAngle: 180,
  compassAnchor: { x: 0.5, y: 0.85, radius: 0.34 },
  palmPoint: null,
};

export class PoseSmoother {
  private smoothedConfidence = 0;
  private active = false;
  private lastHoldTime = 0;
  private consecutiveMatchFrames = 0;

  reset(): void {
    this.smoothedConfidence = 0;
    this.active = false;
    this.lastHoldTime = 0;
    this.consecutiveMatchFrames = 0;
  }

  evaluate(
    landmarks: NormalizedLandmark[] | undefined,
    worldLandmarks: Landmark[] | undefined,
    mode: DetectionMode,
    nowMs: number,
  ): PoseEvaluation {
    if (!landmarks || landmarks.length < 29) {
      this.smoothedConfidence = Math.max(0, this.smoothedConfidence - 0.08);
      if (nowMs - this.lastHoldTime > 1200) {
        this.active = false;
        this.consecutiveMatchFrames = 0;
      }
      return {
        ...DEFAULT_POSE_EVALUATION,
        stanceActive: this.active,
        confidence: this.smoothedConfidence,
      };
    }

    const lShoulder = landmarks[POSE_LANDMARK.LEFT_SHOULDER];
    const rShoulder = landmarks[POSE_LANDMARK.RIGHT_SHOULDER];
    const lElbow = landmarks[POSE_LANDMARK.LEFT_ELBOW];
    const rElbow = landmarks[POSE_LANDMARK.RIGHT_ELBOW];
    const lWrist = landmarks[POSE_LANDMARK.LEFT_WRIST];
    const rWrist = landmarks[POSE_LANDMARK.RIGHT_WRIST];
    const lIndex = landmarks[POSE_LANDMARK.LEFT_INDEX];
    const rIndex = landmarks[POSE_LANDMARK.RIGHT_INDEX];
    const lHip = landmarks[POSE_LANDMARK.LEFT_HIP];
    const rHip = landmarks[POSE_LANDMARK.RIGHT_HIP];
    const lKnee = landmarks[POSE_LANDMARK.LEFT_KNEE];
    const rKnee = landmarks[POSE_LANDMARK.RIGHT_KNEE];
    const lAnkle = landmarks[POSE_LANDMARK.LEFT_ANKLE];
    const rAnkle = landmarks[POSE_LANDMARK.RIGHT_ANKLE];

    const upperBodyVis = Math.min(
      lShoulder.visibility ?? 1,
      rShoulder.visibility ?? 1,
      lHip.visibility ?? 1,
      rHip.visibility ?? 1,
    );
    if (upperBodyVis < 0.25) {
      this.smoothedConfidence = Math.max(0, this.smoothedConfidence - 0.08);
      if (nowMs - this.lastHoldTime > 1200) {
        this.active = false;
        this.consecutiveMatchFrames = 0;
      }
      return {
        ...DEFAULT_POSE_EVALUATION,
        stanceActive: this.active,
        confidence: this.smoothedConfidence,
      };
    }

    const w = worldLandmarks && worldLandmarks.length >= 29 ? worldLandmarks : landmarks;
    const wlShoulder = w[POSE_LANDMARK.LEFT_SHOULDER];
    const wrShoulder = w[POSE_LANDMARK.RIGHT_SHOULDER];
    const wlElbow = w[POSE_LANDMARK.LEFT_ELBOW];
    const wrElbow = w[POSE_LANDMARK.RIGHT_ELBOW];
    const wlWrist = w[POSE_LANDMARK.LEFT_WRIST];
    const wrWrist = w[POSE_LANDMARK.RIGHT_WRIST];
    const wlHip = w[POSE_LANDMARK.LEFT_HIP];
    const wrHip = w[POSE_LANDMARK.RIGHT_HIP];
    const wlKnee = w[POSE_LANDMARK.LEFT_KNEE];
    const wrKnee = w[POSE_LANDMARK.RIGHT_KNEE];
    const wlAnkle = w[POSE_LANDMARK.LEFT_ANKLE];
    const wrAnkle = w[POSE_LANDMARK.RIGHT_ANKLE];

    const shoulderWidth2D = Math.max(0.04, dist2D(lShoulder, rShoulder));
    const avgShoulderY = (lShoulder.y + rShoulder.y) * 0.5;
    const avgHipY = (lHip.y + rHip.y) * 0.5;
    const torsoHeight2D = Math.max(0.06, Math.abs(avgHipY - avgShoulderY));

    // 1. Evaluate Lower Body (Wide Horse Squat) with Hysteresis
    const kneeVis = Math.min(lKnee.visibility ?? 1, rKnee.visibility ?? 1);
    const ankleVis = Math.min(lAnkle.visibility ?? 1, rAnkle.visibility ?? 1);

    const kneesInFrame =
      kneeVis > 0.28 &&
      lKnee.y <= 1.0 &&
      rKnee.y <= 1.0 &&
      lKnee.y >= avgHipY - 0.06;

    const anklesInFrame =
      ankleVis > 0.25 &&
      lAnkle.y <= 1.05 &&
      rAnkle.y <= 1.05;

    const ankleSpread = Math.abs(lAnkle.x - rAnkle.x);
    const kneeSpread = Math.abs(lKnee.x - rKnee.x);
    const ankleShoulderRatio = ankleSpread / shoulderWidth2D;
    const kneeShoulderRatio = kneeSpread / shoulderWidth2D;

    const leftKneeAngle = angle3D(wlHip, wlKnee, wlAnkle);
    const rightKneeAngle = angle3D(wrHip, wrKnee, wrAnkle);
    const avgKneeAngle = (leftKneeAngle + rightKneeAngle) * 0.5;

    const avgKneeY = (lKnee.y + rKnee.y) * 0.5;
    const thighDropRatio = (avgKneeY - avgHipY) / torsoHeight2D;

    const expectsLegsInAuto = kneesInFrame || avgHipY < 0.68;
    const requiresLegs =
      mode === 'full' || (mode === 'auto' && expectsLegsInAuto);

    // Strict entry vs generous hold hysteresis
    const wideBaseEnter = kneeShoulderRatio >= 1.24 || ankleShoulderRatio >= 1.22;
    const deepSquatEnter = thighDropRatio <= 0.64 || avgKneeAngle <= 142;

    const wideBaseHold = kneeShoulderRatio >= 1.06 || ankleShoulderRatio >= 1.06;
    const deepSquatHold = thighDropRatio <= 0.78 || avgKneeAngle <= 156;

    const isWideSquat = requiresLegs
      ? kneesInFrame && wideBaseEnter && deepSquatEnter
      : true;
    const holdsWideSquat = requiresLegs
      ? kneesInFrame && wideBaseHold && deepSquatHold
      : true;

    // 2. Evaluate Upper Body (Raised Forward Palm Strike + Chambered Hip Fist) with Hysteresis
    const checkArmPair = (side: 'left' | 'right') => {
      const sShoulder = side === 'left' ? lShoulder : rShoulder;
      const sElbow = side === 'left' ? lElbow : rElbow;
      const sWrist = side === 'left' ? lWrist : rWrist;
      const sIndex = side === 'left' ? lIndex : rIndex;

      const wsShoulder = side === 'left' ? wlShoulder : wrShoulder;
      const wsElbow = side === 'left' ? wlElbow : wrElbow;
      const wsWrist = side === 'left' ? wlWrist : wrWrist;

      const cShoulder = side === 'left' ? rShoulder : lShoulder;
      const cElbow = side === 'left' ? rElbow : lElbow;
      const cWrist = side === 'left' ? rWrist : lWrist;
      const cHip = side === 'left' ? rHip : lHip;

      const wcShoulder = side === 'left' ? wrShoulder : wlShoulder;
      const wcElbow = side === 'left' ? wrElbow : wlElbow;
      const wcWrist = side === 'left' ? wrWrist : wlWrist;

      const sWristVis = sWrist.visibility ?? 1;
      const cWristVis = cWrist.visibility ?? 1;

      const extElbow3D = angle3D(wsShoulder, wsElbow, wsWrist);
      const extElbow2D = angle2D(sShoulder, sElbow, sWrist);
      const extElbow = Math.max(extElbow3D, extElbow2D);

      const forwardReachZ = wsShoulder.z - wsWrist.z;
      const reach3D = dist3D(wsShoulder, wsWrist);
      const reach2D = dist2D(sShoulder, sWrist);

      // Strict Entry: raised strike arm
      const wristRaisedEnter =
        sWristVis > 0.3 &&
        sWrist.y >= avgShoulderY - torsoHeight2D * 0.85 &&
        sWrist.y <= avgShoulderY + torsoHeight2D * 0.48;

      const strikeEnter =
        wristRaisedEnter &&
        ((forwardReachZ >= 0.13 && extElbow3D >= 96) ||
          (reach3D >= 0.34 && extElbow3D >= 112 && forwardReachZ >= 0.08) ||
          (extElbow2D >= 132 &&
            reach2D >= shoulderWidth2D * 0.92 &&
            sWrist.y <= avgShoulderY + torsoHeight2D * 0.36));

      // Generous Hold: keeps active while arm stays raised & extended even with Z noise
      const wristRaisedHold =
        sWristVis > 0.2 &&
        sWrist.y >= avgShoulderY - torsoHeight2D * 0.95 &&
        sWrist.y <= avgShoulderY + torsoHeight2D * 0.65;

      const strikeHold =
        wristRaisedHold &&
        (forwardReachZ >= 0.04 ||
          reach3D >= 0.26 ||
          (extElbow2D >= 110 && reach2D >= shoulderWidth2D * 0.68));

      const chamElbow3D = angle3D(wcShoulder, wcElbow, wcWrist);
      const chamElbow2D = angle2D(cShoulder, cElbow, cWrist);
      const chamElbow = Math.min(chamElbow3D, chamElbow2D);

      // Strict Entry: chambered fist
      const chamberVerticalEnter =
        cWristVis > 0.28 &&
        cWrist.y >= cShoulder.y + torsoHeight2D * 0.24 &&
        cWrist.y <= cHip.y + torsoHeight2D * 0.28;

      const chamberHorizontalEnter =
        Math.abs(cWrist.x - cHip.x) <= shoulderWidth2D * 0.95 &&
        dist2D(cWrist, cHip) <= torsoHeight2D * 0.9;

      const chamberAsymEnter =
        wcWrist.z >= wsWrist.z + 0.09 &&
        cWrist.y >= sWrist.y + torsoHeight2D * 0.2;

      const chamberEnter =
        chamElbow <= 134 &&
        chamberVerticalEnter &&
        chamberHorizontalEnter &&
        chamberAsymEnter;

      // Generous Hold: chambered fist stays valid while user holds stance
      const chamberVerticalHold =
        cWristVis > 0.2 &&
        cWrist.y >= cShoulder.y + torsoHeight2D * 0.1 &&
        cWrist.y <= cHip.y + torsoHeight2D * 0.45;

      const chamberHorizontalHold =
        Math.abs(cWrist.x - cHip.x) <= shoulderWidth2D * 1.3 ||
        dist2D(cWrist, cHip) <= torsoHeight2D * 1.15;

      const chamberAsymHold =
        wcWrist.z >= wsWrist.z + 0.015 ||
        cWrist.y >= sWrist.y + torsoHeight2D * 0.08;

      const chamberHold =
        chamElbow <= 152 &&
        chamberVerticalHold &&
        chamberHorizontalHold &&
        chamberAsymHold;

      const palmPoint: Point2D = {
        x: sIndex ? (sWrist.x + sIndex.x) * 0.5 : sWrist.x,
        y: sIndex ? (sWrist.y + sIndex.y) * 0.5 : sWrist.y,
      };

      const score =
        (strikeEnter ? 0.5 : strikeHold ? 0.25 : 0) +
        (chamberEnter ? 0.5 : chamberHold ? 0.25 : 0) +
        clamp(forwardReachZ, 0, 0.4) * 0.25 +
        clamp((cWrist.y - sWrist.y) / torsoHeight2D, 0, 0.5) * 0.15;

      return {
        side,
        strikeEnter,
        strikeHold,
        chamberEnter,
        chamberHold,
        extElbow,
        chamElbow,
        palmPoint,
        score,
      };
    };

    const leftCandidate = checkArmPair('left');
    const rightCandidate = checkArmPair('right');
    const best =
      leftCandidate.score >= rightCandidate.score ? leftCandidate : rightCandidate;

    const rawEnterMatch = isWideSquat && best.strikeEnter && best.chamberEnter;
    const rawHoldMatch = holdsWideSquat && best.strikeHold && best.chamberHold;

    // Cleanly detect when user intentionally exits stance (stands straight up or drops both arms)
    const clearlyStandingUp =
      requiresLegs && kneesInFrame && thighDropRatio > 0.84 && avgKneeAngle > 158;
    const armsDroppedDown =
      lWrist.y > avgShoulderY + torsoHeight2D * 0.7 &&
      rWrist.y > avgShoulderY + torsoHeight2D * 0.7;

    if (!this.active) {
      if (rawEnterMatch) {
        this.consecutiveMatchFrames += 1;
        this.lastHoldTime = nowMs;
        if (this.consecutiveMatchFrames >= 3) {
          this.active = true;
        }
      } else {
        this.consecutiveMatchFrames = Math.max(0, this.consecutiveMatchFrames - 1);
      }
    } else {
      if (rawHoldMatch) {
        this.lastHoldTime = nowMs;
      } else {
        const graceMs = clearlyStandingUp || armsDroppedDown ? 500 : 1400;
        if (nowMs - this.lastHoldTime > graceMs) {
          this.active = false;
          this.consecutiveMatchFrames = 0;
        }
      }
    }

    const effectiveSquat = this.active ? holdsWideSquat : isWideSquat;
    const effectiveStrike = this.active ? best.strikeHold : best.strikeEnter;
    const effectiveChamber = this.active ? best.chamberHold : best.chamberEnter;

    let targetConf = 0;
    if (!requiresLegs) {
      targetConf =
        (effectiveStrike ? 0.5 : 0) +
        (effectiveChamber ? 0.5 : 0);
    } else {
      targetConf =
        (effectiveSquat ? 0.4 : 0) +
        (effectiveStrike ? 0.3 : 0) +
        (effectiveChamber ? 0.3 : 0);
    }

    this.smoothedConfidence =
      this.smoothedConfidence * 0.65 + targetConf * 0.35;

    let compassAnchor: CompassAnchor;
    if (anklesInFrame) {
      compassAnchor = {
        x: clamp((lAnkle.x + rAnkle.x) * 0.5, 0.15, 0.85),
        y: clamp(Math.max(lAnkle.y, rAnkle.y) + 0.015, 0.38, 0.94),
        radius: clamp(Math.max(ankleSpread * 0.95, shoulderWidth2D * 1.55), 0.2, 0.44),
      };
    } else if (kneesInFrame) {
      compassAnchor = {
        x: clamp((lKnee.x + rKnee.x) * 0.5, 0.15, 0.85),
        y: clamp(Math.max(lKnee.y, rKnee.y) + 0.14, 0.55, 0.94),
        radius: clamp(Math.max(kneeSpread * 0.85, shoulderWidth2D * 1.5), 0.2, 0.42),
      };
    } else {
      const centerX = clamp((lShoulder.x + rShoulder.x) * 0.5, 0.2, 0.8);
      compassAnchor = {
        x: centerX,
        y: 0.86,
        radius: clamp(shoulderWidth2D * 1.45, 0.22, 0.4),
      };
    }

    return {
      detected: true,
      rawMatch: this.active ? rawHoldMatch : rawEnterMatch,
      stanceActive: this.active,
      confidence: this.smoothedConfidence,
      legsVisible: kneesInFrame,
      isWideSquat: effectiveSquat,
      isStrikeArmExtended: effectiveStrike,
      isChamberedArmReady: effectiveChamber,
      strikeSide: effectiveStrike ? best.side : null,
      ankleShoulderRatio,
      kneeShoulderRatio,
      avgKneeAngle,
      extendedElbowAngle: best.extElbow,
      chamberedElbowAngle: best.chamElbow,
      compassAnchor,
      palmPoint: effectiveStrike ? best.palmPoint : null,
    };
  }
}
