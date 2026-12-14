// Universe Sandbox-Style Interactive Planet & Atmosphere Customizer
(function () {
  const container = document.getElementById("universe-viewport");
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, (container.clientWidth || 800) / (container.clientHeight || 600), 0.1, 1000);
  camera.position.set(0, 2, 10);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
  container.appendChild(renderer.domElement);

  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(10, 6, 10);
  scene.add(sun, new THREE.AmbientLight(0x222834));

  const planetMat = new THREE.MeshStandardMaterial({ color: 0xc2410c, roughness: 0.75 });
  const planet = new THREE.Mesh(new THREE.SphereGeometry(2.5, 48, 48), planetMat);
  const atmoMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.15, side: THREE.BackSide });
  const atmo = new THREE.Mesh(new THREE.SphereGeometry(2.85, 48, 48), atmoMat);
  scene.add(planet, atmo);

  window.updateUniversePlanet = function (radiusKm, rho0, preset) {
    const s = Math.max(0.4, Math.min(1.8, radiusKm / 3389.0));
    planet.scale.set(s, s, s);
    atmo.scale.set(s * 1.12, s * 1.12, s * 1.12);
    atmoMat.opacity = Math.min(0.45, rho0 * 0.25);
    const colors = { Earth: 0x2563eb, Moon: 0x94a3b8, Mars: 0xc2410c, Europa: 0xe2e8f0, Titan: 0xd97706, Custom: 0x7c3aed };
    planetMat.color.setHex(colors[preset] || 0x7c3aed);
  };

  function animate() {
    requestAnimationFrame(animate);
    planet.rotation.y += 0.003;
    renderer.render(scene, camera);
  }
  animate();
})();
