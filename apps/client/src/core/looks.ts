import * as THREE from "three";

// The orb styles a company buys (C65), worn by the 3D core itself: each a layer of light and
// glass around the instrument, in the company's colors. They change only how the core looks; its
// size, rings and heart stay measurements (R5).

/** The bought orb styles that add a layer (the classic orb adds none). */
export const ORB_LOOKS = [
  "orb:nebula",
  "orb:crystal",
  "orb:plasma",
  "orb:aurora",
  "orb:supernova",
] as const;

/** A look around the core: `update` moves it (not called when the core is still). */
export type LookLayer = { group: THREE.Group; update(t: number): void; dispose(): void };

/** Nothing reaches past this: the camera fits the core's largest instrument (MAX_REACH 5.1). */
const LIMIT = 5.05;

/** A soft round light for glows and sparks (no canvas needed). */
export function glowTexture(): THREE.DataTexture {
  const n = 64;
  const data = new Uint8Array(n * n * 4);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const d = Math.hypot(x - n / 2 + 0.5, y - n / 2 + 0.5) / (n / 2);
      const a = Math.max(0, 1 - d) ** 2;
      const i = (y * n + x) * 4;
      data[i] = 255;
      data[i + 1] = 255;
      data[i + 2] = 255;
      data[i + 3] = Math.round(a * 255);
    }
  const texture = new THREE.DataTexture(data, n, n);
  texture.needsUpdate = true;
  return texture;
}

type Colors = { main: THREE.Color; second: THREE.Color };

/** Collects what a layer made, so dispose frees exactly that. */
function keeper() {
  const things: { dispose(): void }[] = [];
  return {
    keep<T extends { dispose(): void }>(x: T): T {
      things.push(x);
      return x;
    },
    dispose() {
      for (const t of things) t.dispose();
    },
  };
}

const additive = {
  transparent: true,
  depthWrite: false,
  blending: THREE.AdditiveBlending,
} as const;

/** Three soft clouds of the company's colors drifting and breathing around the instrument. */
function nebula(c: Colors, R: number): LookLayer {
  const k = keeper();
  const group = new THREE.Group();
  const glow = k.keep(glowTexture());
  const violet = new THREE.Color("#c084fc");
  const tones = [
    c.main,
    c.second,
    c.main.clone().lerp(violet, 0.5),
    c.second.clone().lerp(violet, 0.4),
    c.main,
  ];
  const ring = R * 0.32;
  const size = (R * 0.96 - ring) / Math.SQRT1_2 / 2;
  const clouds = tones.map((color, i) => {
    const sprite = new THREE.Sprite(
      k.keep(new THREE.SpriteMaterial({ map: glow, color, opacity: 0.7, ...additive })),
    );
    sprite.name = `nebula-cloud-${i}`;
    sprite.scale.setScalar(size * 2);
    group.add(sprite);
    return sprite;
  });
  const update = (t: number) => {
    clouds.forEach((s, i) => {
      const a = t * 0.15 + i * 1.26;
      s.position.set(Math.cos(a) * ring, Math.sin(a * 0.7) * ring * 0.5, Math.sin(a) * ring);
      s.material.opacity = 0.6 + 0.2 * Math.sin(t * 0.8 + i);
    });
  };
  return { group, update, dispose: k.dispose };
}

/** Fourteen faceted shards orbiting on a tilted ring, each turning and catching the key light. */
function crystal(c: Colors, R: number): LookLayer {
  const k = keeper();
  const group = new THREE.Group();
  const ring = new THREE.Group();
  ring.rotation.set(0.62, 0.35, 0);
  group.add(ring);
  const size = Math.min(0.24, R * 0.06);
  const radius = R * 0.96 - size * 1.7;
  const geometry = k.keep(new THREE.OctahedronGeometry(size, 0));
  const material = k.keep(
    new THREE.MeshStandardMaterial({
      color: c.main.clone().lerp(new THREE.Color("#ffffff"), 0.12),
      emissive: c.main,
      emissiveIntensity: 0.55,
      metalness: 0.25,
      roughness: 0.08,
      transparent: true,
      opacity: 0.88,
      flatShading: true,
    }),
  );
  const shards = Array.from({ length: 14 }, (_, i) => {
    const shard = new THREE.Mesh(geometry, material);
    const a = (i / 14) * Math.PI * 2;
    shard.position.set(Math.cos(a) * radius, Math.sin(a) * radius, 0);
    shard.scale.set(1, 1.7, 1);
    ring.add(shard);
    return shard;
  });
  const update = (t: number) => {
    ring.rotation.z = t * 0.25;
    shards.forEach((s, i) => {
      s.rotation.set(t * (0.9 + i * 0.05), t * (0.6 + i * 0.07), 0);
    });
  };
  return { group, update, dispose: k.dispose };
}

const RIM_VERTEX = `varying vec3 vNormal;varying vec3 vView;varying vec3 vPos;
void main(){vec4 p=modelViewMatrix*vec4(position,1.0);vNormal=normalize(normalMatrix*normal);vView=normalize(-p.xyz);vPos=normalize(position);gl_Position=projectionMatrix*p;}`;
const RIM_FRAGMENT = `uniform vec3 uMain;uniform vec3 uSecond;uniform float uPulse;uniform float uTime;varying vec3 vNormal;varying vec3 vView;varying vec3 vPos;
void main(){float rim=pow(1.0-abs(dot(vNormal,vView)),2.2);
float flow=0.55+0.45*sin(vPos.y*9.0+uTime*2.6+sin(vPos.x*6.0-uTime*1.7)*2.0)*sin(vPos.z*7.0-uTime*1.9);
vec3 c=mix(uSecond,uMain,flow);gl_FragColor=vec4(c,min(1.0,rim*uPulse*(0.9+1.4*flow)));}`;

/** A hot rim of light around the core that pulses every 2.2 seconds. */
function plasma(c: Colors, R: number): LookLayer {
  const k = keeper();
  const group = new THREE.Group();
  const uniforms = {
    uMain: { value: c.main.clone() },
    uSecond: { value: c.second.clone() },
    uPulse: { value: 1 },
    uTime: { value: 0 },
  };
  const shell = new THREE.Mesh(
    k.keep(new THREE.SphereGeometry(R * 0.74, 40, 20)),
    k.keep(
      new THREE.ShaderMaterial({
        vertexShader: RIM_VERTEX,
        fragmentShader: RIM_FRAGMENT,
        uniforms,
        ...additive,
      }),
    ),
  );
  shell.name = "plasma-shell";
  group.add(shell);
  const update = (t: number) => {
    const beat = 0.5 + 0.5 * Math.sin((t * Math.PI * 2) / 2.2);
    uniforms.uPulse.value = 0.75 + 0.6 * beat ** 2;
    uniforms.uTime.value = t;
    shell.scale.setScalar(1 + 0.03 * beat);
  };
  update(0);
  return { group, update, dispose: k.dispose };
}

const BAND_VERTEX = `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`;
const BAND_FRAGMENT = `uniform vec3 uMain;uniform vec3 uSecond;uniform float uTime;varying vec2 vUv;
void main(){float edge=pow(1.0-abs(vUv.y*2.0-1.0),1.4);float wave=0.6+0.4*sin(vUv.x*37.7+uTime*1.3);
vec3 c=mix(uMain,uSecond,0.5+0.5*sin(vUv.x*12.566+uTime*0.4));float a=edge*wave*0.95;gl_FragColor=vec4(c,a);}`;

/** A ribbon of light around the core: a strip of `radius` with a gentle wave in its height. */
function bandGeometry(radius: number, height: number): THREE.BufferGeometry {
  const segments = 120;
  const positions: number[] = [];
  const uvs: number[] = [];
  const index: number[] = [];
  for (let i = 0; i <= segments; i++) {
    const u = i / segments;
    const a = u * Math.PI * 2;
    const lift = Math.sin(a * 3) * height * 0.35;
    for (const v of [0, 1]) {
      positions.push(Math.cos(a) * radius, lift + (v - 0.5) * height, Math.sin(a) * radius);
      uvs.push(u, v);
    }
    if (i < segments) {
      const b = i * 2;
      index.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(index);
  return g;
}

/** Two ribbons of northern light circling slowly on different tilts. */
function aurora(c: Colors, R: number): LookLayer {
  const k = keeper();
  const group = new THREE.Group();
  const uniforms = {
    uMain: { value: c.main.clone() },
    uSecond: { value: c.second.clone() },
    uTime: { value: 0 },
  };
  const material = k.keep(
    new THREE.ShaderMaterial({
      vertexShader: BAND_VERTEX,
      fragmentShader: BAND_FRAGMENT,
      uniforms,
      side: THREE.DoubleSide,
      ...additive,
    }),
  );
  const height = R * 0.3;
  const tilts: [number, number][] = [
    [0.5, 0.3],
    [-0.75, -0.4],
  ];
  const bands = tilts.map(([x, z], i) => {
    const holder = new THREE.Group();
    holder.rotation.set(x, 0, z);
    const band = new THREE.Mesh(k.keep(bandGeometry(R * (0.8 - 0.07 * i), height)), material);
    holder.add(band);
    group.add(holder);
    return band;
  });
  const update = (t: number) => {
    uniforms.uTime.value = t;
    bands.forEach((b, i) => {
      b.rotation.y = t * (i === 0 ? 0.12 : -0.09);
    });
  };
  return { group, update, dispose: k.dispose };
}

const RAY_VERTEX = `varying float vAlong;uniform float uFrom;uniform float uTo;
void main(){vAlong=(position.y-uFrom)/(uTo-uFrom);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`;
const RAY_FRAGMENT = `uniform vec3 uColor;uniform float uFlare;varying float vAlong;
void main(){float a=pow(1.0-clamp(vAlong,0.0,1.0),1.3)*(0.45+0.9*uFlare);gl_FragColor=vec4(uColor,min(1.0,a));}`;

/** Twenty-four thin rays bursting from the heart, flaring every 1.6 seconds. */
function supernova(c: Colors, R: number): LookLayer {
  const k = keeper();
  const group = new THREE.Group();
  const from = R * 0.22;
  const to = R * 0.97;
  const geometry = k.keep(new THREE.CylinderGeometry(R * 0.018, R * 0.034, to - from, 8, 1, true));
  geometry.translate(0, (from + to) / 2, 0);
  const uniforms = {
    uColor: { value: c.main.clone().lerp(new THREE.Color("#ffffff"), 0.35) },
    uFlare: { value: 0 },
    uFrom: { value: from },
    uTo: { value: to },
  };
  const material = k.keep(
    new THREE.ShaderMaterial({
      vertexShader: RAY_VERTEX,
      fragmentShader: RAY_FRAGMENT,
      uniforms,
      ...additive,
    }),
  );
  const up = new THREE.Vector3(0, 1, 0);
  const count = 24;
  for (let i = 0; i < count; i++) {
    // An even spread over the sphere (a Fibonacci lattice), the same every time.
    const y = 1 - (2 * (i + 0.5)) / count;
    const r = Math.sqrt(1 - y * y);
    const a = i * Math.PI * (3 - Math.sqrt(5));
    const dir = new THREE.Vector3(Math.cos(a) * r, y, Math.sin(a) * r);
    const ray = new THREE.Mesh(geometry, material);
    ray.quaternion.setFromUnitVectors(up, dir);
    group.add(ray);
  }
  const update = (t: number) => {
    const flare = (0.5 + 0.5 * Math.sin((t * Math.PI * 2) / 1.6)) ** 6;
    uniforms.uFlare.value = flare;
    group.scale.setScalar(0.94 + 0.06 * flare);
  };
  update(0);
  return { group, update, dispose: k.dispose };
}

/** A color as light: deep colors are lifted to a bright tone so additive glows show (C57 glass). */
function glowing(color: THREE.Color): THREE.Color {
  const hsl = { h: 0, s: 0, l: 0 };
  color.getHSL(hsl);
  return new THREE.Color().setHSL(hsl.h, Math.max(hsl.s, 0.55), Math.max(hsl.l, 0.62));
}

const BUILDERS: Record<(typeof ORB_LOOKS)[number], (c: Colors, R: number) => LookLayer> = {
  "orb:nebula": nebula,
  "orb:crystal": crystal,
  "orb:plasma": plasma,
  "orb:aurora": aurora,
  "orb:supernova": supernova,
};

/**
 * The layer `look` adds around a core whose instrument reaches `reach`; null for the classic orb
 * or an unknown look. Everything stays within the camera's fit.
 */
export function makeLookLayer(look: string, colors: Colors, reach: number): LookLayer | null {
  const build = BUILDERS[look as (typeof ORB_LOOKS)[number]];
  if (!build) return null;
  const layer = build(
    { main: glowing(colors.main), second: glowing(colors.second) },
    Math.min(reach * 1.3, LIMIT),
  );
  layer.group.name = `look-${look.slice(4)}`;
  layer.update(0);
  return layer;
}
