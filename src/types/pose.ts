export type DetectionMode = 'auto' | 'full' | 'desk';

export type SourceMode = 'camera' | 'demo';

export interface Point2D {
  x: number;
  y: number;
}

export interface CompassAnchor {
  x: number;
  y: number;
  radius: number;
}

export interface PoseEvaluation {
  detected: boolean;
  rawMatch: boolean;
  stanceActive: boolean;
  confidence: number;
  legsVisible: boolean;
  isWideSquat: boolean;
  isStrikeArmExtended: boolean;
  isChamberedArmReady: boolean;
  strikeSide: 'left' | 'right' | null;
  ankleShoulderRatio: number;
  kneeShoulderRatio: number;
  avgKneeAngle: number;
  extendedElbowAngle: number;
  chamberedElbowAngle: number;
  compassAnchor: CompassAnchor;
  palmPoint: Point2D | null;
}

export interface RenderOptions {
  mirrored: boolean;
  showLandmarks: boolean;
  manualPreview: boolean;
  detectionMode: DetectionMode;
}
