// Three.js KSP-Style VAB Builder with OrbitControls & Detailed Aerospace Geometry
(function () {
  const container = document.getElementById("ksp-viewport");
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x060a12);

  const camera = new THREE.PerspectiveCamera(45, (container.clientWidth || 800) / (container.clientHeight || 600), 0.1, 1000);
  camera.position.set(10, 8, 16);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
  container.appendChild(renderer.domElement);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 5, 0);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.3);
  keyLight.position.set(12, 20, 14);
  const fillLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
  fillLight.position.set(-12, 8, -10);
  scene.add(keyLight, fillLight, new THREE.AmbientLight(0x404858));
  scene.add(new THREE.GridHelper(30, 30, 0x38bdf8, 0x162032));

  const rocketGroup = new THREE.Group();
  scene.add(rocketGroup);

  const comSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.32, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0xfacc15, depthTest: false })
  );
  comSphere.renderOrder = 999;
  scene.add(comSphere);

  function buildPartMesh(part) {
    const g = new THREE.Group();
    const h = part.height_m || 1.5;
    const r = (part.diameter_m || 2.0) * 0.5;
    const metal = new THREE.MeshStandardMaterial({ color: 0xdbeafe, metalness: 0.55, roughness: 0.35 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.4 });
    const accent = new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.4, roughness: 0.4 });

    if (part.mesh_profile === "ogive_cone") {
      const cone = new THREE.Mesh(new THREE.ConeGeometry(r, h, 32), metal);
      cone.position.y = h / 2;
      g.add(cone);
    } else if (part.mesh_profile === "bell_ribbed") {
      const bell = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.35, r * 0.85, h * 0.8, 28, 1, true), dark);
      bell.position.y = h * 0.4;
      const ring = new THREE.Mesh(new THREE.TorusGeometry(r * 0.6, 0.06, 8, 24), accent);
      ring.rotation.x = Math.PI / 2;
      ring.position.y = h * 0.65;
      g.add(bell, ring);
    } else if (part.mesh_profile === "quad_bell") {
      const base = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h * 0.4, 24), dark);
      base.position.y = h * 0.8;
      g.add(base);
      [[0.6, 0], [-0.6, 0], [0, 0.6], [0, -0.6]].forEach(([ox, oz]) => {
        const b = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.32, h * 0.65, 16), dark);
        b.position.set(ox, h * 0.32, oz);
        g.add(b);
      });
    } else if (part.mesh_profile === "grid_fins") {
      const body = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 24), metal);
      body.position.y = h / 2;
      g.add(body);
      for (let i = 0; i < 4; i++) {
        const fin = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.08, 0.55), dark);
        const ang = (i * Math.PI) / 2;
        fin.position.set(Math.cos(ang) * (r + 0.35), h / 2, Math.sin(ang) * (r + 0.35));
        fin.rotation.y = -ang;
        g.add(fin);
      }
    } else if (part.mesh_profile === "landing_legs") {
      const ring = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.9, r * 0.9, h * 0.5, 24), dark);
      ring.position.y = h * 0.75;
      g.add(ring);
      for (let i = 0; i < 4; i++) {
        const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.08, h * 1.4, 8), dark);
        const ang = (i * Math.PI) / 2 + Math.PI / 4;
        leg.position.set(Math.cos(ang) * (r + 0.3), h * 0.35, Math.sin(ang) * (r + 0.3));
        leg.rotation.z = Math.cos(ang) * 0.45;
        leg.rotation.x = -Math.sin(ang) * 0.45;
        g.add(leg);
      }
    } else {
      const cyl = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 32), part.category === "tank" ? metal : dark);
      cyl.position.y = h / 2;
      g.add(cyl);
    }
    return g;
  }

  window.renderKspRocket = function (partsList, zCg) {
    while (rocketGroup.children.length) rocketGroup.remove(rocketGroup.children[0]);
    let y = 0;
    (partsList || []).slice().reverse().forEach((part) => {
      const mesh = buildPartMesh(part);
      mesh.position.y = y;
      rocketGroup.add(mesh);
      y += part.height_m || 1.5;
    });
    comSphere.position.set(0, zCg || y * 0.45, 0);
    controls.target.set(0, Math.max(2, y * 0.45), 0);
  };

  window.addEventListener("resize", () => {
    if (!container.clientWidth) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  });

  function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
})();
