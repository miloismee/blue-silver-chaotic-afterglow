import { FilesetResolver, PoseLandmarker, type NormalizedLandmark } from '@mediapipe/tasks-vision';
import {
  Camera,
  CameraOff,
  Eye,
  FlipHorizontal2,
  Maximize2,
  Minimize2,
  Sparkles,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ArchitectureModal } from './components/ArchitectureModal';
import { PoseGuideModal } from './components/PoseGuideModal';
import type { DetectionMode, PoseEvaluation, SourceMode } from './types/pose';
import { AfterglowAudioEngine } from './utils/audioEffects';
import { AfterglowEffectsRenderer } from './utils/effectsRenderer';
import {
  DEFAULT_POSE_EVALUATION,
  PoseSmoother,
  selectPrimaryPoseIndex,
  smoothLandmarks,
} from './utils/poseDetector';

const BASE_PATH = import.meta.env.BASE_URL.endsWith('/')
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;

const DEMO_VIDEO_URL = `${BASE_PATH}assets/demo_akaza.mp4`;

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const inferenceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const rendererRef = useRef<AfterglowEffectsRenderer | null>(null);
  const smootherRef = useRef<PoseSmoother>(new PoseSmoother());
  const audioRef = useRef<AfterglowAudioEngine>(new AfterglowAudioEngine());
  const rawLandmarksRef = useRef<NormalizedLandmark[] | undefined>(undefined);
  const smoothedLandmarksRef = useRef<NormalizedLandmark[] | undefined>(undefined);
  const latestEvalRef = useRef<PoseEvaluation>(DEFAULT_POSE_EVALUATION);

  const [sourceMode, setSourceMode] = useState<SourceMode>('camera');
  const [detectionMode, setDetectionMode] = useState<DetectionMode>('auto');
  const [mirrored, setMirrored] = useState(true);
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [manualPreview, setManualPreview] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [cameraStatus, setCameraStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [poseMetrics, setPoseMetrics] = useState<PoseEvaluation>(DEFAULT_POSE_EVALUATION);
  const [guideOpen, setGuideOpen] = useState(false);
  const [archOpen, setArchOpen] = useState(false);
  const [snapshotNotice, setSnapshotNotice] = useState(false);

  // Refs synced for the 60fps animation loop without recreating it
  const optionsRef = useRef({
    mirrored,
    showLandmarks,
    manualPreview,
    detectionMode,
  });
  optionsRef.current = {
    mirrored,
    showLandmarks,
    manualPreview,
    detectionMode,
  };

  useEffect(() => {
    audioRef.current.setEnabled(soundEnabled);
  }, [soundEnabled]);

  const emptyMaskStreakRef = useRef(0);
  const usingCpuFallbackRef = useRef(false);

  // Initialize MediaPipe PoseLandmarker once on mount
  useEffect(() => {
    let cancelled = false;
    rendererRef.current = new AfterglowEffectsRenderer();
    inferenceCanvasRef.current = document.createElement('canvas');

    async function initPoseModel() {
      try {
        const vision = await FilesetResolver.forVisionTasks(`${BASE_PATH}mediapipe/wasm`);
        let landmarker: PoseLandmarker;
        try {
          landmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: `${BASE_PATH}mediapipe/models/pose_landmarker_lite.task`,
              delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numPoses: 2,
            minPoseDetectionConfidence: 0.4,
            minPosePresenceConfidence: 0.4,
            minTrackingConfidence: 0.4,
            outputSegmentationMasks: true,
          });
        } catch {
          usingCpuFallbackRef.current = true;
          landmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: `${BASE_PATH}mediapipe/models/pose_landmarker_lite.task`,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numPoses: 2,
            minPoseDetectionConfidence: 0.4,
            minPosePresenceConfidence: 0.4,
            minTrackingConfidence: 0.4,
            outputSegmentationMasks: true,
          });
        }

        if (cancelled) {
          landmarker.close();
          return;
        }
        landmarkerRef.current = landmarker;
        setModelReady(true);
      } catch (err) {
        if (!cancelled) {
          setModelError(
            err instanceof Error
              ? err.message
              : 'Failed to initialize browser pose detection engine.',
          );
        }
      }
    }

    void initPoseModel();

    return () => {
      cancelled = true;
      landmarkerRef.current?.close();
      landmarkerRef.current = null;
    };
  }, []);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
  }, []);

  const resetTracking = useCallback(() => {
    smootherRef.current.reset();
    rendererRef.current?.clearMask();
    rawLandmarksRef.current = undefined;
    smoothedLandmarksRef.current = undefined;
    latestEvalRef.current = DEFAULT_POSE_EVALUATION;
  }, []);

  const startWebcam = useCallback(async () => {
    stopStream();
    setCameraStatus('loading');
    setCameraError(null);
    resetTracking();

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraStatus('error');
      setCameraError('Camera API is unavailable in this browser context.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 960 },
          height: { ideal: 540 },
          frameRate: { ideal: 30, max: 60 },
        },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        video.removeAttribute('src');
        video.loop = false;
        await video.play();
      }
      setCameraStatus('ready');
    } catch (err) {
      setCameraStatus('error');
      setCameraError(
        err instanceof Error && err.name === 'NotAllowedError'
          ? 'Camera permission was denied. Enable camera access or test with the demo clip.'
          : 'No active webcam detected. Connect a camera or switch to Demo Video.',
      );
    }
  }, [resetTracking, stopStream]);

  const startDemoVideo = useCallback(async () => {
    stopStream();
    setCameraStatus('loading');
    setCameraError(null);
    resetTracking();

    const video = videoRef.current;
    if (!video) return;

    video.srcObject = null;
    video.src = DEMO_VIDEO_URL;
    video.loop = true;
    video.muted = true;
    try {
      await video.play();
      setCameraStatus('ready');
    } catch {
      setCameraStatus('error');
      setCameraError('Unable to play the built-in demo clip in this browser. Try uploading an MP4 or WebM file.');
    }
  }, [resetTracking, stopStream]);

  // Switch active media source when sourceMode changes
  useEffect(() => {
    if (sourceMode === 'camera') {
      setMirrored(true);
      void startWebcam();
    } else if (sourceMode === 'demo') {
      setMirrored(false);
      void startDemoVideo();
    }
    return () => {
      if (sourceMode === 'camera') {
        stopStream();
      }
    };
  }, [sourceMode, startWebcam, startDemoVideo, stopStream]);

  useEffect(() => {
    return () => {
      stopStream();
    };
  }, [stopStream]);

  // Main 60fps rendering loop + throttled downscaled pose inference (~30Hz)
  useEffect(() => {
    let rafId = 0;
    let lastVideoTime = -1;
    let lastInferMs = 0;
    let lastTimestampMs = 0;
    let lastUiUpdateMs = 0;
    let prevEffectActive = false;

    const tick = () => {
      rafId = requestAnimationFrame(tick);
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const renderer = rendererRef.current;
      const infCanvas = inferenceCanvasRef.current;
      if (!video || !canvas || !renderer || !infCanvas) return;
      if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
        return;
      }

      // Cap display canvas at 960px wide for crisp rendering at locked 60fps
      const targetW = Math.min(960, video.videoWidth);
      const targetH = Math.round((targetW / video.videoWidth) * video.videoHeight);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const nowMs = performance.now();
      const landmarker = landmarkerRef.current;

      // Run MediaPipe on a tiny 320px-wide offscreen canvas at ~30Hz
      if (
        landmarker &&
        video.currentTime !== lastVideoTime &&
        nowMs - lastInferMs >= 28
      ) {
        lastVideoTime = video.currentTime;
        lastInferMs = nowMs;

        const infW = 320;
        const infH = Math.max(180, Math.round((infW / video.videoWidth) * video.videoHeight));
        if (infCanvas.width !== infW || infCanvas.height !== infH) {
          infCanvas.width = infW;
          infCanvas.height = infH;
        }
        const infCtx = infCanvas.getContext('2d', { alpha: false });
        if (infCtx) {
          infCtx.drawImage(video, 0, 0, infW, infH);
          const monotonicTs = Math.max(lastTimestampMs + 1, Math.round(nowMs));
          lastTimestampMs = monotonicTs;

          landmarker.detectForVideo(infCanvas, monotonicTs, (result) => {
            const primaryIdx = selectPrimaryPoseIndex(result.landmarks);
            const lms = result.landmarks?.[primaryIdx];
            const worldLms = result.worldLandmarks?.[primaryIdx];
            rawLandmarksRef.current = lms;

            const evaluation = smootherRef.current.evaluate(
              lms,
              worldLms,
              optionsRef.current.detectionMode,
              nowMs,
            );
            latestEvalRef.current = evaluation;

            if (
              result.segmentationMasks &&
              result.segmentationMasks.length > 0 &&
              renderer.shouldUpdateMask(
                optionsRef.current.manualPreview,
                evaluation.rawMatch || evaluation.stanceActive,
                nowMs,
              )
            ) {
              const mask =
                result.segmentationMasks[primaryIdx] ?? result.segmentationMasks[0];
              const ok = renderer.updateSegmentationMask(mask, video, nowMs);
              if (ok) {
                emptyMaskStreakRef.current = 0;
              } else {
                emptyMaskStreakRef.current += 1;
                if (emptyMaskStreakRef.current >= 5 && !usingCpuFallbackRef.current) {
                  usingCpuFallbackRef.current = true;
                  void landmarker.setOptions({
                    baseOptions: {
                      modelAssetPath: `${BASE_PATH}mediapipe/models/pose_landmarker_lite.task`,
                      delegate: 'CPU',
                    },
                  });
                }
              }
            }
          });
        }
      }

      // Smooth landmark positions every 60fps frame for fluid skeleton motion
      smoothedLandmarksRef.current = smoothLandmarks(
        smoothedLandmarksRef.current,
        rawLandmarksRef.current,
        0.52,
      );

      const currentEval = latestEvalRef.current;
      const isEffectActive = currentEval.stanceActive || optionsRef.current.manualPreview;
      if (isEffectActive && !prevEffectActive) {
        audioRef.current.playIgnition();
      }
      prevEffectActive = isEffectActive;

      const ctx = canvas.getContext('2d', { alpha: false });
      if (ctx) {
        renderer.renderFrame(
          ctx,
          canvas.width,
          canvas.height,
          video,
          smoothedLandmarksRef.current,
          currentEval,
          optionsRef.current,
          nowMs,
        );
      }

      if (nowMs - lastUiUpdateMs > 100) {
        lastUiUpdateMs = nowMs;
        setPoseMetrics(currentEval);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // Fullscreen listener
  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const handleToggleFullscreen = async () => {
    const el = stageRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      await el.requestFullscreen?.();
    } else {
      await document.exitFullscreen?.();
    }
  };

  const handleCaptureFrame = () => {
    const canvas = canvasRef.current;
    if (!canvas || canvas.width === 0) return;
    const dataUrl = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `blue-silver-afterglow-${Date.now()}.png`;
    a.click();
    setSnapshotNotice(true);
    window.setTimeout(() => setSnapshotNotice(false), 1800);
  };

  const activeNow = poseMetrics.stanceActive || manualPreview;
  const showLegReadout =
    detectionMode === 'full' || (detectionMode === 'auto' && poseMetrics.legsVisible);

  return (
    <div className="min-h-screen bg-[#090D16] text-slate-100 flex flex-col">
      {/* Top Bar Contract: [Brand title] — [4 nav links] — [1 primary CTA] */}
      <header className="border-b border-slate-800/90 bg-[#090D16]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1360px] items-center justify-between gap-8 px-6 py-3.5">
          <a
            href="#stage"
            className="text-lg font-bold tracking-tight text-slate-50 whitespace-nowrap shrink-0"
          >
            Blue Silver Studio
          </a>

          <nav
            aria-label="Primary"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-400"
          >
            <button
              type="button"
              onClick={() => setSourceMode('camera')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                sourceMode === 'camera'
                  ? 'border-sky-400 text-slate-50'
                  : 'border-transparent hover:text-slate-200'
              }`}
            >
              Live Camera
            </button>
            <button
              type="button"
              onClick={() => setSourceMode('demo')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                sourceMode === 'demo'
                  ? 'border-sky-400 text-slate-50'
                  : 'border-transparent hover:text-slate-200'
              }`}
            >
              Demo Video
            </button>
            <button
              type="button"
              onClick={() => setGuideOpen(true)}
              className="py-1 border-b-2 border-transparent transition-colors hover:text-slate-200 whitespace-nowrap shrink-0"
            >
              Pose Guide
            </button>
            <button
              type="button"
              onClick={() => setArchOpen(true)}
              className="py-1 border-b-2 border-transparent transition-colors hover:text-slate-200 whitespace-nowrap shrink-0"
            >
              Architecture
            </button>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleCaptureFrame}
              disabled={cameraStatus !== 'ready'}
              className="rounded-lg bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950 transition-colors hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45 whitespace-nowrap shrink-0"
            >
              {snapshotNotice ? 'Saved PNG' : 'Capture Frame'}
            </button>
          </div>
        </div>
      </header>

      {/* Main Viewport Stage */}
      <main id="stage" className="mx-auto flex w-full max-w-[1360px] flex-1 flex-col px-4 py-5 sm:px-6">
        {/* Compact mobile navigation row */}
        <div className="mb-3 flex items-center gap-4 overflow-x-auto pb-1 text-sm font-medium text-slate-400 md:hidden">
          <button
            type="button"
            onClick={() => setSourceMode('camera')}
            className={`whitespace-nowrap shrink-0 ${sourceMode === 'camera' ? 'text-sky-300' : ''}`}
          >
            Live Camera
          </button>
          <button
            type="button"
            onClick={() => setSourceMode('demo')}
            className={`whitespace-nowrap shrink-0 ${sourceMode === 'demo' ? 'text-sky-300' : ''}`}
          >
            Demo Video
          </button>
          <button
            type="button"
            onClick={() => setGuideOpen(true)}
            className="whitespace-nowrap shrink-0"
          >
            Pose Guide
          </button>
          <button
            type="button"
            onClick={() => setArchOpen(true)}
            className="whitespace-nowrap shrink-0"
          >
            Architecture
          </button>
        </div>

        {/* Camera & VFX Stage */}
        <section
          ref={stageRef}
          aria-label="Camera visual effects viewport"
          className="relative flex w-full flex-1 items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-[#050811] min-h-[380px] sm:min-h-[480px] lg:min-h-[560px]"
        >
          {/* Hidden source video element */}
          <video
            ref={videoRef}
            playsInline
            muted
            className="hidden"
            onError={() => {
              if (sourceMode !== 'camera') {
                setCameraStatus('error');
                setCameraError('Video stream could not be loaded.');
              }
            }}
          />

          {/* Real-time Compositing Canvas */}
          <canvas
            ref={canvasRef}
            className={`max-h-[72vh] w-full object-contain ${
              cameraStatus === 'ready' ? 'block' : 'hidden'
            }`}
          />

          {/* Fullscreen control inside stage */}
          {cameraStatus === 'ready' && (
            <button
              type="button"
              onClick={handleToggleFullscreen}
              className="absolute right-3 top-3 z-20 rounded-lg border border-slate-700/80 bg-slate-950/75 p-2.5 text-slate-200 transition-colors hover:bg-slate-900 hover:text-white"
              aria-label={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
            >
              {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
            </button>
          )}

          {/* Subtle loading / camera fallback overlay */}
          {cameraStatus !== 'ready' && (
            <div className="flex max-w-md flex-col items-center px-6 py-12 text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-xl border border-slate-800 bg-slate-900 text-sky-400">
                {cameraStatus === 'loading' ? (
                  <Camera className="h-6 w-6" />
                ) : (
                  <CameraOff className="h-6 w-6 text-rose-400" />
                )}
              </div>
              <h1 className="text-xl font-semibold tracking-tight text-slate-100 text-balance">
                {cameraStatus === 'loading'
                  ? 'Initializing Camera and Pose Model'
                  : 'Camera Access Unavailable'}
              </h1>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">
                {cameraError ??
                  modelError ??
                  'Allow browser camera access to perform Akaza’s Blue Silver Chaotic Afterglow stance in real time.'}
              </p>

              <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
                <button
                  type="button"
                  onClick={() => {
                    setSourceMode('camera');
                    void startWebcam();
                  }}
                  className="rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-sky-400 whitespace-nowrap shrink-0"
                >
                  Enable Camera
                </button>
                <button
                  type="button"
                  onClick={() => setSourceMode('demo')}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm font-medium text-slate-200 transition-colors hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  Run Demo Video
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Control Deck & Unboxed Stance Readout */}
        <section
          aria-label="Controls and pose detection status"
          className="mt-4 flex flex-col gap-4 border-t border-slate-800/80 pt-4 lg:flex-row lg:items-center lg:justify-between"
        >
          {/* Functional Controls */}
          <div className="flex flex-wrap items-center gap-2.5">
            {/* Stance Mode Segmented Control */}
            <div
              role="group"
              aria-label="Pose detection mode"
              className="flex items-center rounded-lg border border-slate-800 bg-[#0F1623] p-1"
            >
              <button
                type="button"
                onClick={() => setDetectionMode('auto')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  detectionMode === 'auto'
                    ? 'bg-slate-800 text-slate-50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Auto
              </button>
              <button
                type="button"
                onClick={() => setDetectionMode('full')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  detectionMode === 'full'
                    ? 'bg-slate-800 text-slate-50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Full Squat
              </button>
              <button
                type="button"
                onClick={() => setDetectionMode('desk')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  detectionMode === 'desk'
                    ? 'bg-slate-800 text-slate-50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Desk
              </button>
            </div>

            <button
              type="button"
              onClick={() => setManualPreview((v) => !v)}
              aria-pressed={manualPreview}
              className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                manualPreview
                  ? 'border-sky-400/70 bg-sky-500/15 text-sky-200'
                  : 'border-slate-800 bg-[#0F1623] text-slate-300 hover:bg-slate-800/80'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              <span>Preview Effect</span>
            </button>

            <button
              type="button"
              onClick={() => setShowLandmarks((v) => !v)}
              aria-pressed={showLandmarks}
              className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                showLandmarks
                  ? 'border-sky-400/70 bg-sky-500/15 text-sky-200'
                  : 'border-slate-800 bg-[#0F1623] text-slate-300 hover:bg-slate-800/80'
              }`}
            >
              <Eye className="h-3.5 w-3.5" />
              <span>Skeleton</span>
            </button>

            <button
              type="button"
              onClick={() => setMirrored((v) => !v)}
              aria-pressed={mirrored}
              className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                mirrored
                  ? 'border-slate-600 bg-slate-800 text-slate-100'
                  : 'border-slate-800 bg-[#0F1623] text-slate-300 hover:bg-slate-800/80'
              }`}
            >
              <FlipHorizontal2 className="h-3.5 w-3.5" />
              <span>Mirror</span>
            </button>

            <button
              type="button"
              onClick={() => setSoundEnabled((v) => !v)}
              aria-pressed={soundEnabled}
              className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                soundEnabled
                  ? 'border-sky-400/70 bg-sky-500/15 text-sky-200'
                  : 'border-slate-800 bg-[#0F1623] text-slate-300 hover:bg-slate-800/80'
              }`}
            >
              {soundEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
              <span>Sound</span>
            </button>
          </div>

          {/* Clean Unboxed Pose Checkpoints Readout */}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 tabular-nums">
            <span className={activeNow ? 'font-semibold text-sky-300' : 'text-slate-300'}>
              {activeNow ? 'Active: Blue Silver Afterglow' : modelReady ? 'Pose Ready' : 'Loading Model'}
            </span>
            <span aria-hidden="true">·</span>
            {showLegReadout ? (
              <>
                <span className={poseMetrics.isWideSquat ? 'text-emerald-300' : 'text-slate-400'}>
                  Wide Squat: {poseMetrics.isWideSquat ? 'Matched' : 'Waiting'}{' '}
                  ({poseMetrics.kneeShoulderRatio.toFixed(1)}x)
                </span>
                <span aria-hidden="true">·</span>
              </>
            ) : (
              <>
                <span className="text-slate-400">Upper-Body Tracking</span>
                <span aria-hidden="true">·</span>
              </>
            )}
            <span className={poseMetrics.isStrikeArmExtended ? 'text-emerald-300' : 'text-slate-400'}>
              Strike Palm: {poseMetrics.isStrikeArmExtended ? 'Extended' : 'Waiting'}
            </span>
            <span aria-hidden="true">·</span>
            <span className={poseMetrics.isChamberedArmReady ? 'text-emerald-300' : 'text-slate-400'}>
              Chambered Fist: {poseMetrics.isChamberedArmReady ? 'Ready' : 'Waiting'}
            </span>
          </div>
        </section>
      </main>

      <PoseGuideModal open={guideOpen} onClose={() => setGuideOpen(false)} />
      <ArchitectureModal open={archOpen} onClose={() => setArchOpen(false)} />
    </div>
  );
}
