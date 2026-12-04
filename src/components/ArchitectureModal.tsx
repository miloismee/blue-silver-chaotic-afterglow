import { X } from 'lucide-react';

interface ArchitectureModalProps {
  open: boolean;
  onClose: () => void;
}

export function ArchitectureModal({ open, onClose }: ArchitectureModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-labelledby="arch-modal-title"
    >
      <div
        className="w-full max-w-2xl rounded-xl border border-slate-800 bg-[#0F1623] p-6 text-slate-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h2
              id="arch-modal-title"
              className="text-xl font-semibold tracking-tight text-slate-50"
            >
              Browser Pipeline Architecture
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              100% client-side computer vision, segmentation compositing, and real-time canvas rendering.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-2 text-slate-400 transition-colors hover:bg-slate-800 hover:text-slate-100"
            aria-label="Close architecture overview"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-5 space-y-5 text-sm leading-relaxed text-slate-300">
          <div className="border-b border-slate-800/70 pb-4">
            <h3 className="font-medium text-sky-300">01. 3D World Landmarks Against Foreshortening</h3>
            <p className="mt-1 text-slate-400">
              MediaPipe PoseLandmarker runs in WebAssembly with local WASM and model assets. Thrusting a palm straight toward a webcam causes severe 2D foreshortening, so strike-arm evaluation reads 3D <code className="font-mono text-xs text-slate-200">worldLandmarks</code> depth (<code className="font-mono text-xs text-slate-200">shoulder.z - wrist.z</code>) and 3D elbow angles alongside torso-normalized squat ratios.
            </p>
          </div>

          <div className="border-b border-slate-800/70 pb-4">
            <h3 className="font-medium text-sky-300">02. Live Person Segmentation &amp; Crimson Afterimages</h3>
            <p className="mt-1 text-slate-400">
              Enabling <code className="font-mono text-xs text-slate-200">outputSegmentationMasks</code> produces a per-frame foreground alpha mask. The renderer composites blurred crimson ghost silhouettes flanking the user behind the crisp foreground cutout, placing the 3D-foreshortened floor compass behind the subject.
            </p>
          </div>

          <div>
            <h3 className="font-medium text-sky-300">03. Temporal Hysteresis &amp; Web Audio Synthesis</h3>
            <p className="mt-1 text-slate-400">
              A 2-frame activation latch and 450ms–1500ms hysteresis release grace window prevent single-frame jitter from flickering the effect. On ignition, Web Audio synthesizes a sub-bass shockwave and crystalline harmonic chord directly in the browser without external audio assets.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
