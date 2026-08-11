/**
 * ============================================================================
 * HANDS-ON: KLASIFIKASI LAND COVER SENTINEL-2 MENGGUNAKAN RANDOM FOREST
 * ============================================================================
 */

// ============================================================================
// >>> PILIH ROI <<<
// ============================================================================
var roi = roi; 
var geom = ee.Geometry(roi);

// ============================================================================
// >>> SESI 1: MENENTUKAN WILAYAH & MEMANGGIL CITRA <<<
// ============================================================================
Map.centerObject(geom, 11);
var roi_area_ha = ee.Number(geom.area({maxError: 1})).divide(10000);
print('Luas Wilayah Kajian (ha):', roi_area_ha);

Map.addLayer(ee.FeatureCollection([ee.Feature(geom)]).style({color: 'FFFF00', fillColor: '00000000', width: 2}), {}, 'Batas ROI', true);

var start_date = '2026-01-01';
var end_date   = '2026-08-05';
var max_metadata_cloud = 20;

var sentinel_2_sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(geom).filterDate(start_date, end_date)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', max_metadata_cloud));

var sentinel_2_cloud = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
  .filterBounds(geom).filterDate(start_date, end_date);

var joined_collection = ee.ImageCollection(
  ee.Join.saveFirst('cloud_image').apply({
    primary: sentinel_2_sr, secondary: sentinel_2_cloud,
    condition: ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'})
  })
).filter(ee.Filter.notNull(['cloud_image']));

function add_quality_score(image) {
  var bad_pixel = ee.Image(image.get('cloud_image')).select('probability').gte(65)
    .or(image.select('SCL').remap([1, 3, 8, 9, 10, 11], [1, 1, 1, 1, 1, 1], 0)).rename('bad_pixel').unmask(1, false);
  
  var stats = bad_pixel.reduceRegion({reducer: ee.Reducer.mean(), geometry: geom, scale: 20, maxPixels: 1e10, tileScale: 4});
  return image.set({bad_pixel_roi_percent: ee.Number(stats.get('bad_pixel')).multiply(100)});
}

var best_image = ee.Image(joined_collection.map(add_quality_score).sort('bad_pixel_roi_percent', true).first());
print('Citra Terpilih (Paling Bersih di ROI):', best_image.date().format('YYYY-MM-dd'));

var clear_pixel_mask = ee.Image(best_image.get('cloud_image')).select('probability').lt(65)
  .and(best_image.select('SCL').remap([1, 3, 8, 9, 10, 11], [1, 1, 1, 1, 1, 1], 0).not());

var selected_image = best_image.select(['B2', 'B3', 'B4', 'B8']).multiply(0.0001).updateMask(clear_pixel_mask).clip(geom);

Map.addLayer(selected_image, {bands: ['B4', 'B3', 'B2'], min: 0.02, max: 0.30, gamma: 1.1}, 'Citra True Color');
Map.addLayer(selected_image, {bands: ['B8', 'B4', 'B3'], min: 0.02, max: 0.40, gamma: 1.1}, 'Citra False Color', false);

// ============================================================================
// >>> JEDA: LAKUKAN DIGITASI SAMPEL POLIGON  <<<
// ============================================================================


// ============================================================================
// >>> SESI 2: MENGHITUNG INDEKS & MENYIAPKAN DATA LATIH <<<
// ============================================================================
var classification_scale = 10;
var predictor_bands = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI'];

var ndvi = selected_image.normalizedDifference(['B8', 'B4']).rename('NDVI');
var ndwi = selected_image.normalizedDifference(['B3', 'B8']).rename('NDWI');
var predictor_image = selected_image.addBands([ndvi, ndwi]).toFloat();

var class_names = ee.List(['tubuh_air', 'vegetasi', 'area_terbangun_perkerasan', 'lahan_terbuka']);

function prepare_samples(fc, code, name) {
  return ee.FeatureCollection(fc).map(function(f) {
    return f.set({'class': code, 'class_name': name, 'polygon_area_m2': f.geometry().area({maxError: 1})});
  });
}

var all_samples = prepare_samples(sampel_air, 0, 'tubuh_air')
  .merge(prepare_samples(sampel_vegetasi, 1, 'vegetasi'))
  .merge(prepare_samples(sampel_terbangun, 2, 'area_terbangun_perkerasan'))
  .merge(prepare_samples(sampel_lahan_terbuka, 3, 'lahan_terbuka'));

print('====================================================');
print('PEMERIKSAAN POLIGON SAMPEL');
print('====================================================');
print('Jumlah seluruh poligon:', all_samples.size());
print('Jumlah poligon per kelas:', all_samples.aggregate_histogram('class_name'));
print('Statistik luas poligon (m²):', all_samples.aggregate_stats('polygon_area_m2'));

var split_samples = all_samples.randomColumn('split_random', 42);
var training_polygons = split_samples.filter(ee.Filter.lt('split_random', 0.70));
var validation_polygons = split_samples.filter(ee.Filter.gte('split_random', 0.70));

print('====================================================');
print('PEMBAGIAN POLIGON (70% TRAINING, 30% VALIDASI)');
print('====================================================');
print('Poligon training per kelas:', training_polygons.aggregate_histogram('class_name'));
print('Poligon validasi per kelas:', validation_polygons.aggregate_histogram('class_name'));

var training_pixels = predictor_image.sampleRegions({
  collection: training_polygons, properties: ['class', 'class_name'], scale: classification_scale, tileScale: 4
});
var validation_pixels = predictor_image.sampleRegions({
  collection: validation_polygons, properties: ['class', 'class_name'], scale: classification_scale, tileScale: 4
});

print('====================================================');
print('EKSTRAKSI PIKSEL DARI POLIGON');
print('====================================================');
print('Piksel training per kelas:', training_pixels.aggregate_histogram('class_name'));
print('Piksel validasi per kelas:', validation_pixels.aggregate_histogram('class_name'));


// ============================================================================
// >>> SESI 3: MACHINE LEARNING (RANDOM FOREST) & VALIDASI <<<
// ============================================================================

var rf_classifier = ee.Classifier.smileRandomForest({
  numberOfTrees: 100,         
  variablesPerSplit: 4,      
  minLeafPopulation: 2,       
  bagFraction: 0.3,           
  maxNodes: 20,              
  seed: 42                    
}).train({
  features: training_pixels, 
  classProperty: 'class', 
  inputProperties: predictor_bands
});

var dict_importance = ee.Dictionary(rf_classifier.explain().get('importance'));
print(ui.Chart.feature.byProperty(ee.FeatureCollection([ee.Feature(null, dict_importance)]), predictor_bands)
  .setChartType('ColumnChart').setOptions({title: 'Random Forest Variable Importance', legend: {position: 'none'}}));

var validation_prediction = validation_pixels.classify(rf_classifier, 'classification');
var validation_matrix = validation_prediction.errorMatrix('class', 'classification');

print('====================================================');
print('VALIDASI INDEPENDEN (AKURASI MODEL)');
print('====================================================');
print('Confusion matrix validasi:', validation_matrix);
print('Overall accuracy (OA):', validation_matrix.accuracy());
print('Producer accuracy (Recall):', validation_matrix.producersAccuracy());
print('User accuracy (Precision):', validation_matrix.consumersAccuracy());
print('Kappa Coefficient:', validation_matrix.kappa());
print('F1-score:', validation_matrix.fscore(1));


// ============================================================================
// >>> SESI 4: PEMETAAN & VISUALISASI LAND COVER <<<
// ============================================================================
var lc_classified = predictor_image.select(predictor_bands).classify(rf_classifier).rename('lc').toUint8().clip(geom);

var class_palette = ['0000FF', '008000', 'FF0000', 'D2B48C'];
var class_labels = ['Tubuh air', 'Vegetasi', 'Area terbangun/perkerasan', 'Lahan terbuka'];

Map.addLayer(lc_classified, {min: 0, max: 3, palette: class_palette}, 'Hasil Klasifikasi Tutupan Lahan');

// Membangun Legenda Peta
var legend_panel = ui.Panel({style: {position: 'bottom-left', padding: '10px', backgroundColor: 'white'}});
legend_panel.add(ui.Label('Legenda', {fontWeight: 'bold', fontSize: '16px', margin: '0 0 8px 0'}));

for (var i = 0; i < class_labels.length; i++) {
  var color_box = ui.Label('', {backgroundColor: '#' + class_palette[i], border: '1px solid #666', padding: '8px', margin: '0 8px 5px 0'});
  var class_label = ui.Label(class_labels[i], {fontSize: '13px', margin: '1px 0 5px 0'});
  legend_panel.add(ui.Panel([color_box, class_label], ui.Panel.Layout.Flow('horizontal')));
}
Map.add(legend_panel);

// Menghitung Luas Area
var pixel_area_ha = ee.Image.pixelArea().divide(10000).rename('area_ha');

var area_by_class = pixel_area_ha.addBands(lc_classified.rename('class')).reduceRegion({
  reducer: ee.Reducer.sum().group({groupField: 1, groupName: 'class'}),
  geometry: geom, scale: classification_scale, maxPixels: 1e13, tileScale: 4
});

var area_table = ee.FeatureCollection(ee.List(area_by_class.get('groups')).map(function(item) {
  var dict = ee.Dictionary(item);
  var class_code = ee.Number(dict.get('class')).toInt();
  return ee.Feature(null, {'class_name': class_names.get(class_code), 'area_ha': dict.get('sum')});
}));

print('====================================================');
print('LUAS SETIAP KELAS');
print('====================================================');
print('Tabel luas setiap kelas:', area_table);
print(ui.Chart.feature.byFeature(area_table, 'class_name', ['area_ha'])
  .setChartType('ColumnChart')
  .setOptions({
    title: 'Luas Setiap Kelas Tutupan Lahan (Hektare)', 
    legend: {position: 'none'}, 
    vAxis: {title: 'Luas (Ha)'},
    hAxis: {
      slantedText: true, 
      slantedTextAngle: 45 // Memiringkan teks 45 derajat agar rapi
    }
  })
);


// ============================================================================
// >>> SESI 5: EKSPOR DATA KE GOOGLE DRIVE <<<
// ============================================================================
var export_name = 'LandCover_Sentinel2_RandomForest';

Export.image.toDrive({
  image: lc_classified.unmask(255).toUint8(),
  description: export_name + '_Raster',
  folder: 'Pelatihan_GEE',
  region: geom,
  scale: classification_scale,
  maxPixels: 1e13,
  formatOptions: {cloudOptimized: true, noData: 255}
});

Export.table.toDrive({
  collection: area_table,
  description: export_name + '_TabelLuas',
  folder: 'Pelatihan_GEE',
  fileFormat: 'CSV'
});