export function SceneLighting() {
  return (
    <>
      <ambientLight intensity={0.75} color="#ffffff" />
      <directionalLight
        position={[10, 16, 10]}
        intensity={1.3}
        color="#ffffff"
        castShadow
        shadow-mapSize-width={1024}
        shadow-mapSize-height={1024}
        shadow-camera-far={50}
        shadow-camera-left={-15}
        shadow-camera-right={15}
        shadow-camera-top={15}
        shadow-camera-bottom={-15}
        shadow-bias={-0.0001}
      />
      <directionalLight position={[-8, 12, -8]} intensity={0.45} color="#e0f2fe" />
      <directionalLight position={[0, 20, 0]} intensity={0.5} color="#ffffff" />
      <directionalLight position={[-10, 8, 10]} intensity={0.35} color="#c7d2fe" />
    </>
  );
}
