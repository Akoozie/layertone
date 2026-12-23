// Turns a blockout.json spec into three.js meshes. Units are metres, Z is up
// (the same frame Blender uses, so cameras and part positions carry over 1:1).
//
// Part kinds:
//   box      size:[x,y,z]                (centred)
//   cylinder radius, height  [radius_top] (axis Z, centred)
//   sphere   radius
//   torus    major, minor  [arc_deg]     (ring in the XY plane)
//   lathe    profile:[[r,z],...]         (revolved around Z)
// Every part: position:[x,y,z], rotation_deg:[x,y,z] (XYZ Euler), material:"role".
export function buildBlockout(THREE, spec) {
  THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
  const root = new THREE.Group();
  const mats = {};
  const matFor = (role) => {
    if (!mats[role]) {
      const m = (spec.materials || {})[role] || {};
      mats[role] = new THREE.MeshStandardMaterial({
        color: new THREE.Color(m.draft_color || m.color || '#b0b0b0'),
        roughness: m.roughness ?? 0.6, metalness: m.metallic ?? 0,
        transparent: (m.alpha ?? 1) < 1, opacity: m.alpha ?? 1,
        side: THREE.DoubleSide,
      });
    }
    return mats[role];
  };
  const toZup = (g) => g.rotateX(Math.PI / 2);   // three builds these around Y
  for (const p of spec.parts) {
    let g;
    switch (p.kind) {
      case 'box': g = new THREE.BoxGeometry(...p.size); break;
      case 'cylinder': g = toZup(new THREE.CylinderGeometry(p.radius_top ?? p.radius, p.radius, p.height, 64)); break;
      case 'sphere': g = new THREE.SphereGeometry(p.radius, 48, 24); break;
      case 'torus': g = new THREE.TorusGeometry(p.major, p.minor, 24, 96, (p.arc_deg ?? 360) * Math.PI / 180); break;
      case 'lathe': g = toZup(new THREE.LatheGeometry(p.profile.map(([r, z]) => new THREE.Vector2(r, z)), 96)); break;
      default: console.warn('unknown part kind', p.kind); continue;
    }
    const mesh = new THREE.Mesh(g, matFor(p.material));
    mesh.name = p.name;
    mesh.position.set(...(p.position || [0, 0, 0]));
    const r = (p.rotation_deg || [0, 0, 0]).map((d) => d * Math.PI / 180);
    mesh.rotation.set(r[0], r[1], r[2], 'XYZ');
    if (p.scale) mesh.scale.set(...p.scale);
    mesh.castShadow = mesh.receiveShadow = true;
    root.add(mesh);
  }
  return root;
}
