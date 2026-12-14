// CesiumJS Open-Source STK Globe
(function () {
  if (typeof Cesium !== "undefined") {
    new Cesium.Viewer("cesiumContainer", {
      imageryProvider: new Cesium.OpenStreetMapImageryProvider({ url: "https://a.tile.openstreetmap.org/" }),
      baseLayerPicker: false,
      geocoder: false,
    });
  }
})();
