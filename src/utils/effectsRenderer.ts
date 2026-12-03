import type { MPMask, NormalizedLandmark } from '@mediapipe/tasks-vision';
import { PoseLandmarker } from '@mediapipe/tasks-vision';
import type { PoseEvaluation, RenderOptions } from '../types/pose';

interface LightBeam {
  xNorm: number;
  coreWidth: number;
  haloWidth: number;
  speed: number;
  phase: number;
  alpha: number;
  hue: 'cyan' | 'silver' | 'crimson';
}

interface DiamondSpark {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  life: number;
  maxLife: number;
  color: string;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function createRadialGlowSprite(size: number, inner: string, mid: string, outer: string): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const gCtx = c.getContext('2d')!;
  const half = size * 0.5;
  const grad = gCtx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0, inner);
  grad.addColorStop(0.35, mid);
  grad.addColorStop(1, outer);
  gCtx.fillStyle = grad;
  gCtx.fillRect(0, 0, size, size);
  return c;
}

function createVerticalBeamSprite(r: number, g: number, b: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 256;
  const bCtx = c.getContext('2d')!;

  const hGrad = bCtx.createLinearGradient(0, 0, 32, 0);
  hGrad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 0)`);
  hGrad.addColorStop(0.38, `rgba(${r}, ${g}, ${b}, 0.25)`);
  hGrad.addColorStop(0.5, 'rgba(255, 255, 255, 0.95)');
  hGrad.addColorStop(0.62, `rgba(${r}, ${g}, ${b}, 0.25)`);
  hGrad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
  bCtx.fillStyle = hGrad;
  bCtx.fillRect(0, 0, 32, 256);

  bCtx.globalCompositeOperation = 'destination-in';
  const vGrad = bCtx.createLinearGradient(0, 0, 0, 256);
  vGrad.addColorStop(0, 'rgba(255,255,255,0)');
  vGrad.addColorStop(0.14, 'rgba(255,255,255,0.85)');
  vGrad.addColorStop(0.55, 'rgba(255,255,255,1)');
  vGrad.addColorStop(0.88, 'rgba(255,255,255,0.65)');
  vGrad.addColorStop(1, 'rgba(255,255,255,0)');
  bCtx.fillStyle = vGrad;
  bCtx.fillRect(0, 0, 32, 256);
  bCtx.globalCompositeOperation = 'source-over';
  return c;
}

/**
 * Reads MediaPipe GPU WebGLTexture segmentation masks via an RGBA8 FBO shader pass.
 * This works around MediaPipe's RED+FLOAT readPixels bug on macOS Metal/ANGLE & Safari.
 */
class WebGLMaskReader {
  private gl: WebGLRenderingContext | WebGL2RenderingContext;
  private program: WebGLProgram;
  private vbo: WebGLBuffer;
  private vao: WebGLVertexArrayObject | null = null;
  private fbo: WebGLFramebuffer;
  private fboTex: WebGLTexture;
  private uMaskLoc: WebGLUniformLocation | null;
  private aPosLoc: number;
  private width = 0;
  private height = 0;
  private pixelBuf = new Uint8Array(0);

  constructor(gl: WebGLRenderingContext | WebGL2RenderingContext) {
    this.gl = gl;

    const vsSrc = `
      attribute vec2 aPos;
      varying vec2 vTex;
      void main(void) {
        vTex = aPos * 0.5 + 0.5;
        gl_Position = vec4(aPos, 0.0, 1.0);
      }
    `;
    const fsSrc = `
      precision mediump float;
      varying vec2 vTex;
      uniform sampler2D uMask;
      void main(void) {
        float m = texture2D(uMask, vTex).r;
        gl_FragColor = vec4(m, m, m, 1.0);
      }
    `;

    const vs = this.compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    this.program = prog;

    this.uMaskLoc = gl.getUniformLocation(prog, 'uMask');
    this.aPosLoc = gl.getAttribLocation(prog, 'aPos');

    this.vbo = gl.createBuffer()!;
    const prevBuf = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, prevBuf);

    if ('createVertexArray' in gl) {
      const gl2 = gl as WebGL2RenderingContext;
      const prevVao = gl2.getParameter(gl2.VERTEX_ARRAY_BINDING);
      this.vao = gl2.createVertexArray();
      gl2.bindVertexArray(this.vao);
      gl2.bindBuffer(gl2.ARRAY_BUFFER, this.vbo);
      gl2.enableVertexAttribArray(this.aPosLoc);
      gl2.vertexAttribPointer(this.aPosLoc, 2, gl2.FLOAT, false, 0, 0);
      gl2.bindVertexArray(prevVao);
      gl2.bindBuffer(gl2.ARRAY_BUFFER, prevBuf);
    }

    this.fbo = gl.createFramebuffer()!;
    this.fboTex = gl.createTexture()!;
  }

  private compileShader(type: number, source: string): WebGLShader {
    const gl = this.gl;
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    return shader;
  }

  readMaskBytes(sourceTex: WebGLTexture, w: number, h: number): Uint8Array | null {
    const gl = this.gl;
    const isWebGL2 = 'createVertexArray' in gl;
    const gl2 = gl as WebGL2RenderingContext;

    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevProg = gl.getParameter(gl.CURRENT_PROGRAM);
    const prevViewport = gl.getParameter(gl.VIEWPORT) as Int32Array;
    const prevActiveTex = gl.getParameter(gl.ACTIVE_TEXTURE) as number;
    gl.activeTexture(gl.TEXTURE0);
    const prevTex0 = gl.getParameter(gl.TEXTURE_BINDING_2D);
    const prevArrayBuf = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
    const prevVao = isWebGL2 ? gl2.getParameter(gl2.VERTEX_ARRAY_BINDING) : null;
    const prevBlend = gl.isEnabled(gl.BLEND);
    const prevDepth = gl.isEnabled(gl.DEPTH_TEST);

    try {
      if (this.width !== w || this.height !== h) {
        this.width = w;
        this.height = h;
        this.pixelBuf = new Uint8Array(w * h * 4);
        gl.bindTexture(gl.TEXTURE_2D, this.fboTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.fboTex, 0);
      gl.viewport(0, 0, w, h);

      if (prevBlend) gl.disable(gl.BLEND);
      if (prevDepth) gl.disable(gl.DEPTH_TEST);

      gl.useProgram(this.program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sourceTex);
      if (this.uMaskLoc) gl.uniform1i(this.uMaskLoc, 0);

      if (isWebGL2 && this.vao) {
        gl2.bindVertexArray(this.vao);
      } else {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
        gl.enableVertexAttribArray(this.aPosLoc);
        gl.vertexAttribPointer(this.aPosLoc, 2, gl.FLOAT, false, 0, 0);
      }

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, this.pixelBuf);
      return this.pixelBuf;
    } catch {
      return null;
    } finally {
      if (isWebGL2) gl2.bindVertexArray(prevVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, prevArrayBuf);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, prevTex0);
      gl.activeTexture(prevActiveTex);
      gl.useProgram(prevProg);
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
      if (prevViewport) gl.viewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
      if (prevBlend) gl.enable(gl.BLEND);
      if (prevDepth) gl.enable(gl.DEPTH_TEST);
    }
  }
}

const LEFT_ARM_EDGES = new Set(['11-13', '13-15', '15-17', '15-19', '15-21', '17-19']);
const RIGHT_ARM_EDGES = new Set(['12-14', '14-16', '16-18', '16-20', '16-22', '18-20']);
const LEG_EDGES = new Set(['23-25', '25-27', '27-29', '27-31', '29-31', '24-26', '26-28', '28-30', '28-32', '30-32']);
const MAJOR_JOINTS = new Set([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]);

export class AfterglowEffectsRenderer {
  private maskCanvas: HTMLCanvasElement;
  private maskCtx: CanvasRenderingContext2D;
  private maskImageData: ImageData | null = null;
  private webglReader: WebGLMaskReader | null = null;
  private webglReaderGl: WebGLRenderingContext | WebGL2RenderingContext | null = null;

  private personCanvas: HTMLCanvasElement;
  private personCtx: CanvasRenderingContext2D;

  private ghostCanvas: HTMLCanvasElement;
  private ghostCtx: CanvasRenderingContext2D;

  private ghostHaloCanvas: HTMLCanvasElement;
  private ghostHaloCtx: CanvasRenderingContext2D;

  private titleSpriteCanvas: HTMLCanvasElement;
  private titleSpriteWidth = 0;

  private cyanGlowSprite: HTMLCanvasElement;
  private cyanBeamSprite: HTMLCanvasElement;
  private silverBeamSprite: HTMLCanvasElement;
  private crimsonBeamSprite: HTMLCanvasElement;

  private vignetteCanvas: HTMLCanvasElement;
  private vignetteW = 0;
  private vignetteH = 0;

  private hasMask = false;
  private effectAlpha = 0;
  private wasActive = false;
  private ignitionBoost = 0;
  private lastMaskUpdateMs = 0;

  private beams: LightBeam[] = [];
  private sparks: DiamondSpark[] = [];
  private lastTimeMs = 0;

  constructor() {
    this.maskCanvas = document.createElement('canvas');
    this.maskCtx = this.maskCanvas.getContext('2d', { willReadFrequently: false })!;

    this.personCanvas = document.createElement('canvas');
    this.personCtx = this.personCanvas.getContext('2d')!;

    this.ghostCanvas = document.createElement('canvas');
    this.ghostCtx = this.ghostCanvas.getContext('2d')!;

    this.ghostHaloCanvas = document.createElement('canvas');
    this.ghostHaloCtx = this.ghostHaloCanvas.getContext('2d')!;

    this.titleSpriteCanvas = document.createElement('canvas');
    this.vignetteCanvas = document.createElement('canvas');

    this.cyanGlowSprite = createRadialGlowSprite(
      96,
      'rgba(255, 255, 255, 0.95)',
      'rgba(125, 211, 252, 0.42)',
      'rgba(56, 189, 248, 0)',
    );

    this.cyanBeamSprite = createVerticalBeamSprite(56, 189, 248);
    this.silverBeamSprite = createVerticalBeamSprite(186, 230, 253);
    this.crimsonBeamSprite = createVerticalBeamSprite(244, 63, 94);

    this.initBeams();
  }

  private initBeams(): void {
    this.beams = [];
    const count = 30;
    for (let i = 0; i < count; i++) {
      const xNorm = 0.08 + (i / (count - 1)) * 0.84 + (Math.random() - 0.5) * 0.015;
      const edgeDist = Math.abs(xNorm - 0.5);
      const hue: LightBeam['hue'] =
        edgeDist > 0.22 && Math.random() > 0.55
          ? 'crimson'
          : Math.random() > 0.45
            ? 'cyan'
            : 'silver';
      this.beams.push({
        xNorm,
        coreWidth: 6 + Math.random() * 14,
        haloWidth: 18 + Math.random() * 26,
        speed: 0.45 + Math.random() * 1.15,
        phase: Math.random() * Math.PI * 2,
        alpha: 0.22 + Math.random() * 0.42,
        hue,
      });
    }
  }

  shouldUpdateMask(manualPreview: boolean, rawMatch: boolean, nowMs: number): boolean {
    const active = manualPreview || rawMatch || this.effectAlpha > 0.01;
    if (!active) return false;
    return !this.hasMask || nowMs - this.lastMaskUpdateMs >= 42;
  }

  clearMask(): void {
    this.hasMask = false;
  }

  /**
   * Extracts segmentation mask safely across CPU Float32Array and GPU WebGLTexture,
   * returning true if non-zero foreground pixels were successfully extracted.
   */
  updateSegmentationMask(
    mask: MPMask | undefined,
    video: HTMLVideoElement,
    nowMs: number,
  ): boolean {
    if (!mask || video.videoWidth === 0 || video.videoHeight === 0) {
      return false;
    }

    const mw = mask.width;
    const mh = mask.height;
    if (mw === 0 || mh === 0) return false;

    this.lastMaskUpdateMs = nowMs;

    if (this.maskCanvas.width !== mw || this.maskCanvas.height !== mh) {
      this.maskCanvas.width = mw;
      this.maskCanvas.height = mh;
      this.maskImageData = this.maskCtx.createImageData(mw, mh);
    }

    const imgData = this.maskImageData!;
    const data = imgData.data;
    let nonZeroCount = 0;

    // Path 1: CPU Float32Array (zero GPU readback)
    if (mask.hasFloat32Array()) {
      const floatMask = mask.getAsFloat32Array();
      for (let i = 0; i < floatMask.length; i++) {
        const v = floatMask[i];
        let alpha = 0;
        if (v > 0.24) {
          alpha = v >= 0.68 ? 255 : Math.round(smoothstep(0.24, 0.68, v) * 255);
          nonZeroCount += 1;
        }
        const idx = i * 4;
        data[idx] = 255;
        data[idx + 1] = 255;
        data[idx + 2] = 255;
        data[idx + 3] = alpha;
      }
    } else if (mask.hasWebGLTexture() && mask.canvas) {
      // Path 2: WebGL2/WebGL1 RGBA8 FBO readback (avoids RED+FLOAT bug on macOS Metal/ANGLE)
      const gl =
        (mask.canvas as HTMLCanvasElement).getContext('webgl2') ||
        (mask.canvas as HTMLCanvasElement).getContext('webgl');
      if (gl) {
        if (!this.webglReader || this.webglReaderGl !== gl) {
          this.webglReader = new WebGLMaskReader(gl);
          this.webglReaderGl = gl;
        }
        const rgbaBytes = this.webglReader.readMaskBytes(mask.getAsWebGLTexture(), mw, mh);
        if (rgbaBytes) {
          const total = mw * mh;
          for (let i = 0; i < total; i++) {
            const v = rgbaBytes[i * 4] / 255;
            let alpha = 0;
            if (v > 0.24) {
              alpha = v >= 0.68 ? 255 : Math.round(smoothstep(0.24, 0.68, v) * 255);
              nonZeroCount += 1;
            }
            const idx = i * 4;
            data[idx] = 255;
            data[idx + 1] = 255;
            data[idx + 2] = 255;
            data[idx + 3] = alpha;
          }
        }
      }
    }

    // Fallback check using MediaPipe's built-in reader if WebGL path returned empty
    if (nonZeroCount === 0) {
      try {
        const floatMask = mask.getAsFloat32Array();
        for (let i = 0; i < floatMask.length; i++) {
          const v = floatMask[i];
          let alpha = 0;
          if (v > 0.24) {
            alpha = v >= 0.68 ? 255 : Math.round(smoothstep(0.24, 0.68, v) * 255);
            nonZeroCount += 1;
          }
          const idx = i * 4;
          data[idx] = 255;
          data[idx + 1] = 255;
          data[idx + 2] = 255;
          data[idx + 3] = alpha;
        }
      } catch {
        return false;
      }
    }

    if (nonZeroCount < 12) {
      return false;
    }

    this.maskCtx.putImageData(imgData, 0, 0);

    // 1. Crisp foreground person cutout
    const pw = Math.min(640, video.videoWidth);
    const ph = Math.round((pw / video.videoWidth) * video.videoHeight);
    if (this.personCanvas.width !== pw || this.personCanvas.height !== ph) {
      this.personCanvas.width = pw;
      this.personCanvas.height = ph;
    }

    const pCtx = this.personCtx;
    pCtx.globalCompositeOperation = 'source-over';
    pCtx.clearRect(0, 0, pw, ph);
    pCtx.drawImage(this.maskCanvas, 0, 0, pw, ph);
    pCtx.globalCompositeOperation = 'source-in';
    pCtx.drawImage(video, 0, 0, pw, ph);
    pCtx.globalCompositeOperation = 'source-over';

    // 2. Crimson ghost silhouette (vivid crimson body with subtle shading)
    const gw = 240;
    const gh = Math.max(135, Math.round((gw / video.videoWidth) * video.videoHeight));
    if (this.ghostCanvas.width !== gw || this.ghostCanvas.height !== gh) {
      this.ghostCanvas.width = gw;
      this.ghostCanvas.height = gh;
    }

    const gCtx = this.ghostCtx;
    gCtx.globalCompositeOperation = 'source-over';
    gCtx.clearRect(0, 0, gw, gh);
    gCtx.drawImage(this.maskCanvas, 0, 0, gw, gh);

    gCtx.globalCompositeOperation = 'source-in';
    const baseGrad = gCtx.createLinearGradient(0, 0, 0, gh);
    baseGrad.addColorStop(0, '#be123c');
    baseGrad.addColorStop(0.45, '#f43f5e');
    baseGrad.addColorStop(1, '#e11d48');
    gCtx.fillStyle = baseGrad;
    gCtx.fillRect(0, 0, gw, gh);

    gCtx.globalCompositeOperation = 'source-atop';
    gCtx.globalAlpha = 0.24;
    gCtx.drawImage(video, 0, 0, gw, gh);
    gCtx.globalAlpha = 1;
    gCtx.fillStyle = 'rgba(225, 29, 72, 0.42)';
    gCtx.fillRect(0, 0, gw, gh);
    gCtx.globalCompositeOperation = 'source-over';

    // 3. Soft Gaussian red outer glow aura on tiny 160x90 canvas
    const hw = 160;
    const hh = Math.max(90, Math.round((hw / video.videoWidth) * video.videoHeight));
    if (this.ghostHaloCanvas.width !== hw || this.ghostHaloCanvas.height !== hh) {
      this.ghostHaloCanvas.width = hw;
      this.ghostHaloCanvas.height = hh;
    }
    const hCtx = this.ghostHaloCtx;
    hCtx.globalCompositeOperation = 'source-over';
    hCtx.clearRect(0, 0, hw, hh);
    hCtx.save();
    hCtx.filter = 'blur(7px)';
    hCtx.globalAlpha = 0.75;
    const offsets: Array<[number, number]> = [
      [0, 0],
      [-3, 0],
      [3, 0],
      [0, -3],
      [0, 3],
    ];
    for (const [ox, oy] of offsets) {
      hCtx.drawImage(this.maskCanvas, ox, oy, hw, hh);
    }
    hCtx.restore();
    hCtx.globalCompositeOperation = 'source-in';
    const haloGrad = hCtx.createLinearGradient(0, 0, 0, hh);
    haloGrad.addColorStop(0, 'rgba(244, 63, 94, 0.95)');
    haloGrad.addColorStop(0.55, 'rgba(255, 42, 85, 1)');
    haloGrad.addColorStop(1, 'rgba(225, 29, 72, 0.95)');
    hCtx.fillStyle = haloGrad;
    hCtx.fillRect(0, 0, hw, hh);
    hCtx.globalCompositeOperation = 'source-over';

    this.hasMask = true;
    return true;
  }

  private ensureVignetteCache(width: number, height: number): void {
    if (this.vignetteW === width && this.vignetteH === height) return;
    this.vignetteW = width;
    this.vignetteH = height;
    this.vignetteCanvas.width = width;
    this.vignetteCanvas.height = height;
    const vCtx = this.vignetteCanvas.getContext('2d')!;
    vCtx.clearRect(0, 0, width, height);
    vCtx.fillStyle = 'rgba(5, 12, 28, 0.42)';
    vCtx.fillRect(0, 0, width, height);

    const vignette = vCtx.createRadialGradient(
      width * 0.5,
      height * 0.52,
      width * 0.16,
      width * 0.5,
      height * 0.52,
      width * 0.72,
    );
    vignette.addColorStop(0, 'rgba(14, 165, 233, 0)');
    vignette.addColorStop(0.68, 'rgba(8, 18, 40, 0.34)');
    vignette.addColorStop(1, 'rgba(2, 6, 18, 0.78)');
    vCtx.fillStyle = vignette;
    vCtx.fillRect(0, 0, width, height);
  }

  private ensureTitleSprite(width: number): void {
    if (this.titleSpriteWidth === width) return;
    this.titleSpriteWidth = width;
    const fontSize = Math.round(Math.max(30, Math.min(68, width * 0.056)));
    const spriteW = width;
    const spriteH = Math.round(fontSize * 2.1);

    this.titleSpriteCanvas.width = spriteW;
    this.titleSpriteCanvas.height = spriteH;
    const tCtx = this.titleSpriteCanvas.getContext('2d')!;
    tCtx.clearRect(0, 0, spriteW, spriteH);

    const cx = spriteW * 0.5;
    const cy = spriteH * 0.42;

    const lineY = cy + fontSize * 0.78;
    const lineGrad = tCtx.createLinearGradient(width * 0.08, 0, width * 0.92, 0);
    lineGrad.addColorStop(0, 'rgba(56, 189, 248, 0)');
    lineGrad.addColorStop(0.18, 'rgba(56, 189, 248, 0.65)');
    lineGrad.addColorStop(0.5, 'rgba(224, 242, 254, 0.95)');
    lineGrad.addColorStop(0.82, 'rgba(56, 189, 248, 0.65)');
    lineGrad.addColorStop(1, 'rgba(56, 189, 248, 0)');

    tCtx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
    tCtx.lineWidth = 6;
    tCtx.beginPath();
    tCtx.moveTo(width * 0.08, lineY);
    tCtx.lineTo(width * 0.92, lineY);
    tCtx.stroke();

    tCtx.strokeStyle = lineGrad;
    tCtx.lineWidth = 1.6;
    tCtx.beginPath();
    tCtx.moveTo(width * 0.08, lineY);
    tCtx.lineTo(width * 0.92, lineY);
    tCtx.stroke();

    tCtx.font = `800 ${fontSize}px "Shippori Mincho", "Noto Serif JP", serif`;
    tCtx.textAlign = 'center';
    tCtx.textBaseline = 'middle';

    tCtx.shadowColor = 'rgba(56, 189, 248, 0.95)';
    tCtx.shadowBlur = 24;
    const textGrad = tCtx.createLinearGradient(0, cy - fontSize * 0.45, 0, cy + fontSize * 0.45);
    textGrad.addColorStop(0, '#ffffff');
    textGrad.addColorStop(0.55, '#e0f2fe');
    textGrad.addColorStop(1, '#bae6fd');
    tCtx.fillStyle = textGrad;
    tCtx.fillText('青銀亂殘光', cx, cy);

    tCtx.shadowBlur = 0;
    tCtx.strokeStyle = 'rgba(14, 165, 233, 0.45)';
    tCtx.lineWidth = 1.2;
    tCtx.strokeText('青銀亂殘光', cx, cy);
  }

  renderFrame(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    video: HTMLVideoElement,
    landmarks: NormalizedLandmark[] | undefined,
    evaluation: PoseEvaluation,
    options: RenderOptions,
    nowMs: number,
  ): void {
    const dt =
      this.lastTimeMs > 0 ? Math.min(0.05, (nowMs - this.lastTimeMs) / 1000) : 0.016;
    this.lastTimeMs = nowMs;

    const isActive = evaluation.stanceActive || options.manualPreview;
    if (isActive && !this.wasActive) {
      this.ignitionBoost = 1;
      this.spawnSparks(width, height, evaluation, options.mirrored, 24);
    }
    this.wasActive = isActive;

    const targetAlpha = isActive ? 1 : 0;
    const rate = isActive ? 8.5 : 3.6;
    this.effectAlpha += (targetAlpha - this.effectAlpha) * Math.min(1, dt * rate);
    if (this.effectAlpha < 0.004 && !isActive) {
      this.effectAlpha = 0;
    }
    this.ignitionBoost = Math.max(0, this.ignitionBoost - dt * 1.9);

    ctx.save();
    if (options.mirrored) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, width, height);
    ctx.restore();

    if (this.effectAlpha > 0.01) {
      const alpha = this.effectAlpha;
      const anchorX = options.mirrored
        ? (1 - evaluation.compassAnchor.x) * width
        : evaluation.compassAnchor.x * width;
      const anchorY = evaluation.compassAnchor.y * height;
      const compassRadius = Math.max(width * 0.25, evaluation.compassAnchor.radius * width);

      this.ensureVignetteCache(width, height);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.drawImage(this.vignetteCanvas, 0, 0);
      if (this.ignitionBoost > 0.01) {
        ctx.fillStyle = `rgba(186, 230, 253, ${0.18 * this.ignitionBoost})`;
        ctx.fillRect(0, 0, width, height);
      }
      ctx.restore();

      this.drawCompassFormation(
        ctx,
        anchorX,
        anchorY,
        compassRadius,
        nowMs,
        alpha,
        this.ignitionBoost,
      );

      if (this.hasMask) {
        this.drawCrimsonAfterimages(
          ctx,
          width,
          height,
          anchorX,
          compassRadius,
          nowMs,
          alpha,
          options.mirrored,
        );

        ctx.save();
        ctx.globalAlpha = Math.min(1, alpha * 1.15);
        if (options.mirrored) {
          ctx.translate(width, 0);
          ctx.scale(-1, 1);
        }
        ctx.drawImage(this.personCanvas, 0, 0, width, height);
        ctx.restore();
      }

      this.drawLightBeams(ctx, width, height, nowMs, alpha);

      if (isActive && this.sparks.length < 36 && Math.random() < 0.42) {
        this.spawnSparks(width, height, evaluation, options.mirrored, 1);
      }
      this.updateAndDrawSparks(ctx, dt, alpha);

      this.ensureTitleSprite(width);
      ctx.save();
      const y = Math.max(46, height * 0.095);
      const scale = 1 + this.ignitionBoost * 0.08;
      ctx.globalAlpha = Math.min(1, alpha * 1.05);
      ctx.translate(width * 0.5, y);
      ctx.scale(scale, scale);
      ctx.drawImage(
        this.titleSpriteCanvas,
        -this.titleSpriteCanvas.width * 0.5,
        -this.titleSpriteCanvas.height * 0.42,
      );
      ctx.restore();
    } else {
      this.sparks = [];
    }

    if (options.showLandmarks && landmarks && landmarks.length > 0) {
      this.drawLandmarkOverlay(ctx, width, height, landmarks, evaluation, options.mirrored);
    }
  }

  private drawCompassFormation(
    ctx: CanvasRenderingContext2D,
    cx: number,
    cy: number,
    radius: number,
    nowMs: number,
    alpha: number,
    boost: number,
  ): void {
    const t = nowMs * 0.001;
    const scale = 0.88 + 0.12 * alpha + boost * 0.06;
    const r = radius * scale;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, 0.31);

    const floorGlow = ctx.createRadialGradient(0, 0, r * 0.08, 0, 0, r * 1.15);
    floorGlow.addColorStop(0, `rgba(125, 211, 252, ${0.26 * alpha})`);
    floorGlow.addColorStop(0.6, `rgba(56, 189, 248, ${0.14 * alpha})`);
    floorGlow.addColorStop(1, 'rgba(14, 165, 233, 0)');
    ctx.fillStyle = floorGlow;
    ctx.beginPath();
    ctx.arc(0, 0, r * 1.15, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = `rgba(56, 189, 248, ${0.28 * alpha})`;
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = `rgba(224, 242, 254, ${0.92 * alpha})`;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = `rgba(186, 230, 253, ${0.72 * alpha})`;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.925, 0, Math.PI * 2);
    ctx.stroke();

    ctx.save();
    ctx.rotate(t * 0.18);

    ctx.strokeStyle = `rgba(224, 242, 254, ${0.72 * alpha})`;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < 72; i++) {
      const angle = (i / 72) * Math.PI * 2;
      const major = i % 6 === 0;
      const inner = major ? r * 0.87 : r * 0.9;
      const outer = r * 0.96;
      ctx.moveTo(Math.cos(angle) * inner, Math.sin(angle) * inner);
      ctx.lineTo(Math.cos(angle) * outer, Math.sin(angle) * outer);
    }
    ctx.stroke();

    ctx.strokeStyle = `rgba(224, 242, 254, ${0.92 * alpha})`;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i < 12; i++) {
      const angle = (i / 12) * Math.PI * 2;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);

      if (i % 2 === 0) {
        const baseR = r * 0.34;
        const midR = r * 0.58;
        const tipR = r * 0.86;
        const halfW = r * 0.135;

        const bx = cos * baseR;
        const by = sin * baseR;
        const tx = cos * tipR;
        const ty = sin * tipR;
        const lx = cos * midR - sin * halfW;
        const ly = sin * midR + cos * halfW;
        const rx = cos * midR + sin * halfW;
        const ry = sin * midR - cos * halfW;

        ctx.moveTo(bx, by);
        ctx.lineTo(lx, ly);
        ctx.lineTo(tx, ty);
        ctx.lineTo(rx, ry);
        ctx.closePath();

        ctx.moveTo(bx, by);
        ctx.lineTo(tx, ty);
      } else {
        const innerR = r * 0.34;
        const midR = r * 0.64;
        const tipR = r * 0.82;
        const halfW = r * 0.085;

        const lx = cos * midR - sin * halfW;
        const ly = sin * midR + cos * halfW;
        const tx = cos * tipR;
        const ty = sin * tipR;
        const rx = cos * midR + sin * halfW;
        const ry = sin * midR - cos * halfW;

        ctx.moveTo(lx, ly);
        ctx.lineTo(tx, ty);
        ctx.lineTo(rx, ry);

        ctx.moveTo(cos * innerR, sin * innerR);
        ctx.lineTo(cos * (midR * 0.92), sin * (midR * 0.92));
      }
    }
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = `rgba(186, 230, 253, ${0.82 * alpha})`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.34, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = `rgba(125, 211, 252, ${0.48 * alpha})`;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.25, 0, Math.PI * 2);
    ctx.stroke();

    ctx.restore();
  }

  private drawCrimsonAfterimages(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    anchorX: number,
    compassRadius: number,
    nowMs: number,
    alpha: number,
    mirrored: boolean,
  ): void {
    const t = nowMs * 0.001;
    const mainSpread = Math.max(width * 0.21, compassRadius * 0.72) * (0.78 + 0.22 * alpha);
    const innerSpread = mainSpread * 0.48;
    const jitterX = Math.sin(t * 24) * 2.2 * alpha;
    const jitterY = Math.cos(t * 18) * 1.6 * alpha;

    const layers = [
      { dx: -innerSpread, dy: 3, opacity: 0.36, haloOpacity: 0.48, scale: 0.98 },
      { dx: innerSpread, dy: 3, opacity: 0.36, haloOpacity: 0.48, scale: 0.98 },
      { dx: -mainSpread, dy: jitterY, opacity: 0.82, haloOpacity: 0.94, scale: 1.02 },
      { dx: mainSpread, dy: -jitterY, opacity: 0.82, haloOpacity: 0.94, scale: 1.02 },
    ];

    ctx.save();
    ctx.imageSmoothingEnabled = true;

    for (const layer of layers) {
      ctx.save();
      ctx.globalCompositeOperation = 'screen';
      ctx.globalAlpha = layer.haloOpacity * alpha;
      ctx.translate(layer.dx + jitterX, layer.dy);
      ctx.translate(anchorX, height * 0.5);
      ctx.scale(layer.scale * 1.06, layer.scale * 1.04);
      ctx.translate(-anchorX, -height * 0.5);
      if (mirrored) {
        ctx.translate(width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(this.ghostHaloCanvas, 0, 0, width, height);
      ctx.restore();

      ctx.save();
      ctx.globalAlpha = layer.opacity * alpha;
      ctx.translate(layer.dx + jitterX, layer.dy);
      ctx.translate(anchorX, height * 0.5);
      ctx.scale(layer.scale, layer.scale);
      ctx.translate(-anchorX, -height * 0.5);
      if (mirrored) {
        ctx.translate(width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(this.ghostCanvas, 0, 0, width, height);
      ctx.restore();
    }

    ctx.restore();
  }

  private drawLightBeams(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    nowMs: number,
    alpha: number,
  ): void {
    const t = nowMs * 0.001;
    ctx.save();
    ctx.globalCompositeOperation = 'screen';

    for (const beam of this.beams) {
      const flicker = 0.55 + 0.45 * Math.sin(t * beam.speed * 3.8 + beam.phase);
      const x = beam.xNorm * width + Math.sin(t * 1.8 + beam.phase) * 2.5;
      const beamAlpha = beam.alpha * flicker * alpha;

      const sprite =
        beam.hue === 'crimson'
          ? this.crimsonBeamSprite
          : beam.hue === 'cyan'
            ? this.cyanBeamSprite
            : this.silverBeamSprite;

      ctx.globalAlpha = beamAlpha;
      ctx.drawImage(
        sprite,
        x - beam.haloWidth * 0.5,
        0,
        beam.haloWidth,
        height,
      );
    }

    ctx.restore();
  }

  private spawnSparks(
    width: number,
    height: number,
    evaluation: PoseEvaluation,
    mirrored: boolean,
    count: number,
  ): void {
    const anchorX = (mirrored ? 1 - evaluation.compassAnchor.x : evaluation.compassAnchor.x) * width;
    const anchorY = evaluation.compassAnchor.y * height;

    for (let i = 0; i < count; i++) {
      const startX = anchorX + (Math.random() - 0.5) * width * 0.68;
      const startY = anchorY - Math.random() * height * 0.45;
      const palette = ['#ffffff', '#f0f9ff', '#e0f2fe', '#bae6fd'];
      this.sparks.push({
        x: startX,
        y: startY,
        vx: (Math.random() - 0.5) * 18,
        vy: -(55 + Math.random() * 115),
        size: 5 + Math.random() * 8,
        life: 0,
        maxLife: 0.65 + Math.random() * 0.85,
        color: palette[Math.floor(Math.random() * palette.length)],
      });
    }
  }

  private updateAndDrawSparks(
    ctx: CanvasRenderingContext2D,
    dt: number,
    globalAlpha: number,
  ): void {
    ctx.save();
    ctx.globalCompositeOperation = 'screen';

    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const s = this.sparks[i];
      s.life += dt;
      if (s.life >= s.maxLife) {
        this.sparks.splice(i, 1);
        continue;
      }

      s.x += s.vx * dt;
      s.y += s.vy * dt;

      const progress = s.life / s.maxLife;
      const a = Math.sin(progress * Math.PI) * globalAlpha;

      ctx.save();
      ctx.translate(s.x, s.y);
      ctx.globalAlpha = a;

      const glowSize = s.size * 3.2;
      ctx.drawImage(this.cyanGlowSprite, -glowSize * 0.5, -glowSize * 0.5, glowSize, glowSize);

      const w = s.size * 0.44;
      const h = s.size * 1.1;
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.moveTo(0, -h);
      ctx.lineTo(w, 0);
      ctx.lineTo(0, h);
      ctx.lineTo(-w, 0);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    ctx.restore();
  }

  private drawLandmarkOverlay(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    landmarks: NormalizedLandmark[],
    evaluation: PoseEvaluation,
    mirrored: boolean,
  ): void {
    const mapX = (x: number) => (mirrored ? 1 - x : x) * width;
    const mapY = (y: number) => y * height;

    const getEdgeColor = (s: number, e: number): string => {
      const key = s < e ? `${s}-${e}` : `${e}-${s}`;
      if (LEG_EDGES.has(key)) {
        return evaluation.isWideSquat
          ? 'rgba(52, 211, 153, 0.92)'
          : 'rgba(148, 163, 184, 0.72)';
      }
      if (LEFT_ARM_EDGES.has(key)) {
        if (evaluation.strikeSide === 'left' && evaluation.isStrikeArmExtended) {
          return 'rgba(56, 189, 248, 0.98)';
        }
        if (evaluation.strikeSide === 'right' && evaluation.isChamberedArmReady) {
          return 'rgba(125, 211, 252, 0.92)';
        }
        return 'rgba(148, 163, 184, 0.72)';
      }
      if (RIGHT_ARM_EDGES.has(key)) {
        if (evaluation.strikeSide === 'right' && evaluation.isStrikeArmExtended) {
          return 'rgba(56, 189, 248, 0.98)';
        }
        if (evaluation.strikeSide === 'left' && evaluation.isChamberedArmReady) {
          return 'rgba(125, 211, 252, 0.92)';
        }
        return 'rgba(148, 163, 184, 0.72)';
      }
      return evaluation.stanceActive
        ? 'rgba(224, 242, 254, 0.92)'
        : 'rgba(203, 213, 225, 0.78)';
    };

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (const conn of PoseLandmarker.POSE_CONNECTIONS) {
      const a = landmarks[conn.start];
      const b = landmarks[conn.end];
      if (!a || !b) continue;
      if ((a.visibility ?? 1) < 0.2 || (b.visibility ?? 1) < 0.2) continue;

      const x1 = mapX(a.x);
      const y1 = mapY(a.y);
      const x2 = mapX(b.x);
      const y2 = mapY(b.y);

      ctx.strokeStyle = 'rgba(2, 6, 23, 0.65)';
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      ctx.strokeStyle = getEdgeColor(conn.start, conn.end);
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      if (!lm || (lm.visibility ?? 1) < 0.2) continue;
      const x = mapX(lm.x);
      const y = mapY(lm.y);
      const isMajor = MAJOR_JOINTS.has(i);

      if (isMajor) {
        ctx.fillStyle = 'rgba(2, 6, 23, 0.85)';
        ctx.beginPath();
        ctx.arc(x, y, 6.2, 0, Math.PI * 2);
        ctx.fill();

        const isLegJoint = i >= 23;
        const isArmJoint = i >= 13 && i <= 16;
        let dotColor = '#e2e8f0';
        if (isLegJoint && evaluation.isWideSquat) dotColor = '#34d399';
        else if (isArmJoint && (evaluation.isStrikeArmExtended || evaluation.isChamberedArmReady)) {
          dotColor = '#38bdf8';
        } else if (evaluation.stanceActive) {
          dotColor = '#bae6fd';
        }

        ctx.fillStyle = dotColor;
        ctx.beginPath();
        ctx.arc(x, y, 4.1, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = 'rgba(226, 232, 240, 0.7)';
        ctx.beginPath();
        ctx.arc(x, y, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (evaluation.palmPoint && evaluation.isStrikeArmExtended) {
      const px = mapX(evaluation.palmPoint.x);
      const py = mapY(evaluation.palmPoint.y);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 14, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.restore();
  }
}
