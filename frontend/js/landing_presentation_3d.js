// Three.js 60 FPS Game-Quality 6-DOF Powered Descent Viewer (Plume, Pad, Stars, OrbitControls)
(function () {
  const container = document.getElementById("landing-viewport");
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x03050a);
  scene.fog = new THREE.FogExp2(0x03050a, 0.0025);

  const camera = new THREE.PerspectiveCamera(55, (container.clientWidth || 800) / (container.clientHeight || 600), 0.1, 2000);
  camera.position.set(28, 18, 36);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 4, 0);

  // Starfield
  const starGeo = new THREE.BufferGeometry();
  const starPos = [];
  for (let i = 0; i < 1200; i++) {
    starPos.push((Math.random() - 0.5) * 900, Math.random() * 400 + 20, (Math.random() - 0.5) * 900);
  }
  starGeo.setAttribute("position", new THREE.Float32BufferAttribute(starPos, 3));
  scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xffffff, size: 0.7 })));

  // Lighting
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(40, 80, 30);
  sun.castShadow = true;
  scene.add(sun, new THREE.AmbientLight(0x334155));

  // Planetary Terrain & Illuminated Landing Pad
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(400, 400, 32, 32),
    new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.9 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const pad = new THREE.Mesh(
    new THREE.CylinderGeometry(4.5, 5.0, 0.3, 32),
    new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.5 })
  );
  pad.position.y = 0.15;
  const padRing = new THREE.Mesh(
    new THREE.RingGeometry(3.5, 4.0, 32),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide })
  );
  padRing.rotation.x = -Math.PI / 2;
  padRing.position.y = 0.32;
  scene.add(pad, padRing);

  // Lander + Volumetric Exhaust Plume
  const landerGroup = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.CylinderGeometry(0.9, 1.0, 5.0, 24),
    new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.6, roughness: 0.3 })
  );
  body.castShadow = true;
  const plume = new THREE.Mesh(
    new THREE.ConeGeometry(0.9, 6.0, 20),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.75 })
  );
  plume.rotation.x = Math.PI;
  plume.position.y = -5.5;
  landerGroup.add(body, plume);
  landerGroup.position.y = 25;
  scene.add(landerGroup);

  window.updateLandingFrame = function (frame) {
    const px = frame.r[0] * 0.15;
    const py = Math.max(2.6, frame.r[2] * 0.15);
    const pz = frame.r[1] * 0.15;
    landerGroup.position.set(px, py, pz);
    landerGroup.quaternion.set(frame.q[0], frame.q[2], frame.q[1], frame.q[3]);
    const thr = frame.throttle !== undefined ? frame.throttle : 0.6;
    plume.scale.set(0.6 + thr * 0.6, Math.max(0.1, thr * 1.4), 0.6 + thr * 0.6);
    controls.target.set(px, py, pz);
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
