import { X } from 'lucide-react';

interface PoseGuideModalProps {
  open: boolean;
  onClose: () => void;
}

export function PoseGuideModal({ open, onClose }: PoseGuideModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-labelledby="pose-guide-title"
    >
      <div
        className="w-full max-w-2xl rounded-xl border border-slate-800 bg-[#0F1623] p-6 text-slate-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h2
              id="pose-guide-title"
              className="text-xl font-semibold tracking-tight text-slate-50"
            >
              Stance Guide: Blue Silver Chaotic Afterglow
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Match the three biomechanical checkpoints below to ignite the Compass Needle and afterglow effects.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-2 text-slate-400 transition-colors hover:bg-slate-800 hover:text-slate-100"
            aria-label="Close pose guide"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-6 grid gap-6 md:grid-cols-2 md:items-center">
          <div className="flex items-center justify-center rounded-lg border border-slate-800/80 bg-[#090D16] p-5">
            <svg
              viewBox="0 0 280 240"
              className="h-52 w-full"
              aria-label="Diagram of Akaza wide squat and palm strike stance"
            >
              {/* Perspective floor compass */}
              <ellipse
                cx="140"
                cy="202"
                rx="112"
                ry="24"
                fill="none"
                stroke="#38bdf8"
                strokeWidth="1.5"
                strokeOpacity="0.65"
              />
              <ellipse
                cx="140"
                cy="202"
                rx="78"
                ry="16"
                fill="none"
                stroke="#bae6fd"
                strokeWidth="1"
                strokeOpacity="0.45"
                strokeDasharray="4 4"
              />
              {/* Stylized skeleton pose */}
              {/* Head */}
              <circle cx="140" cy="48" r="14" fill="none" stroke="#e2e8f0" strokeWidth="2.5" />
              {/* Spine / Torso */}
              <line x1="140" y1="62" x2="140" y2="122" stroke="#e2e8f0" strokeWidth="3" />
              {/* Shoulders */}
              <line x1="106" y1="76" x2="174" y2="76" stroke="#e2e8f0" strokeWidth="3" />
              {/* Chambered left arm (bent at hip) */}
              <polyline
                points="106,76 90,104 110,118"
                fill="none"
                stroke="#38bdf8"
                strokeWidth="3"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx="110" cy="118" r="5" fill="#38bdf8" />
              {/* Extended right strike arm (thrust forward) */}
              <polyline
                points="174,76 196,80 218,84"
                fill="none"
                stroke="#7dd3fc"
                strokeWidth="3.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx="220" cy="84" r="7" fill="#bae6fd" fillOpacity="0.35" stroke="#e0f2fe" strokeWidth="2" />
              {/* Wide Squat Legs */}
              <line x1="118" y1="122" x2="162" y2="122" stroke="#e2e8f0" strokeWidth="3" />
              <polyline
                points="118,122 86,154 88,198"
                fill="none"
                stroke="#e2e8f0"
                strokeWidth="3"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <polyline
                points="162,122 194,154 192,198"
                fill="none"
                stroke="#e2e8f0"
                strokeWidth="3"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              {/* Callouts */}
              <text x="140" y="232" textAnchor="middle" fill="#7dd3fc" fontSize="11" fontFamily="Outfit, sans-serif">
                Wide stance (&gt;= 1.2x shoulder width)
              </text>
              <text x="224" y="64" textAnchor="middle" fill="#bae6fd" fontSize="11" fontFamily="Outfit, sans-serif">
                Forward palm
              </text>
              <text x="64" y="122" textAnchor="middle" fill="#7dd3fc" fontSize="11" fontFamily="Outfit, sans-serif">
                Chambered fist
              </text>
            </svg>
          </div>

          <div className="space-y-4 text-sm leading-relaxed text-slate-300">
            <div>
              <h3 className="font-medium text-slate-100">01. Wide Horse Stance</h3>
              <p className="mt-1 text-slate-400">
                Step your feet wider than your shoulders and bend your knees into a low martial arts squat.
              </p>
            </div>
            <div>
              <h3 className="font-medium text-slate-100">02. Forward Palm Strike</h3>
              <p className="mt-1 text-slate-400">
                Extend either arm forward toward the camera at chest or shoulder height with an open palm.
              </p>
            </div>
            <div>
              <h3 className="font-medium text-slate-100">03. Chambered Opposite Fist</h3>
              <p className="mt-1 text-slate-400">
                Pull your opposite fist back near your hip or lower ribs. Auto mode detects legs when visible and switches to upper-body tracking when seated at a desk.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
