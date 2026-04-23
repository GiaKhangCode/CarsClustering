package com.mycompany.testmllib;

import java.io.PrintStream;
import java.nio.charset.StandardCharsets;

import org.apache.spark.ml.clustering.GaussianMixture;
import org.apache.spark.ml.clustering.GaussianMixtureModel;
import org.apache.spark.ml.evaluation.ClusteringEvaluator;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.RowFactory;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.Metadata;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;

public class AutoImageSorter {
    public static void main(String[] args) {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        
        System.setProperty("hadoop.home.dir", "C:\\hadoop");
        String inputFolder = "D:\\DoAn\\CarsClustering\\data\\input_cars";      
        String outputFolder = "D:\\DoAn\\CarsClustering\\data\\RGB_output_clusters_v2"; 

        SparkSession spark = SparkSession.builder()
            .appName("AutoImageSorter")
            .master("spark://26.77.66.216:7077")
            
            // Cấu hình định tuyến Driver
            .config("spark.driver.host", "26.77.66.216")
            .config("spark.driver.bindAddress", "0.0.0.0")
            .config("spark.driver.port", "7078")
            
            // [QUAN TRỌNG] Ép TẤT CẢ (Driver + Worker 173 + Worker 128) dùng port 38000
            .config("spark.blockManager.port", "38000")
            
            // Tối ưu RAM và mạng
            .config("spark.executor.memory", "4g")
            .config("spark.network.timeout", "800s")
            .config("spark.executor.heartbeatInterval", "60s")
            .config("spark.port.maxRetries", "10")
            .getOrCreate();


        System.out.println("1. Đang đọc và phân tích màu sắc các tấm ảnh...");
        List<Row> rawData = new ArrayList<>();
        File folder = new File(inputFolder);
        File[] listOfFiles = folder.listFiles();

        if (listOfFiles == null) {
            System.out.println("Không tìm thấy thư mục ảnh đầu vào!");
            return;
        }

        for (File file : listOfFiles) {
            if (file.isFile() && (file.getName().endsWith(".jpg") || file.getName().endsWith(".png"))) {
                try {
                    BufferedImage img = ImageIO.read(file);
                    if (img == null) continue;

                    int width = img.getWidth();
                    int height = img.getHeight();

                    int startX = (int) (width * 0.25);
                    int endX = (int) (width * 0.75);
                    int startY = (int) (height * 0.25);
                    int endY = (int) (height * 0.75);

                    int centerPixels = (endX - startX) * (endY - startY);
                    long sumR = 0, sumG = 0, sumB = 0;

                    for (int x = startX; x < endX; x++) {
                        for (int y = startY; y < endY; y++) {
                            int pixel = img.getRGB(x, y);
                            sumR += (pixel >> 16) & 0xff;
                            sumG += (pixel >> 8) & 0xff;
                            sumB += (pixel) & 0xff;
                        }
                    }

                    double avgR = (double) sumR / centerPixels;
                    double avgG = (double) sumG / centerPixels;
                    double avgB = (double) sumB / centerPixels;

                    rawData.add(RowFactory.create(file.getName(), avgR, avgG, avgB));

                } catch (Exception e) {
                    System.out.println("Lỗi đọc file: " + file.getName());
                }
            }
        }

        StructType schema = new StructType(new StructField[]{
                new StructField("FileName", DataTypes.StringType, false, Metadata.empty()),
                new StructField("R", DataTypes.DoubleType, false, Metadata.empty()),
                new StructField("G", DataTypes.DoubleType, false, Metadata.empty()),
                new StructField("B", DataTypes.DoubleType, false, Metadata.empty())
        });

        Dataset<Row> df = spark.createDataFrame(rawData, schema);

        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(new String[]{"R", "G", "B"})
                .setOutputCol("features");

        Dataset<Row> featureData = assembler.transform(df);
        
        // Cache dữ liệu để vòng lặp train nhiều mô hình không phải đọc lại RAM
        featureData.cache();

        System.out.println("2. Bắt đầu dò tìm K tối ưu cho Gaussian Mixture Model (GMM)...");
        
        int bestK = 2;
        double bestSilhouette = -1.0;
        GaussianMixtureModel bestModel = null;
        Dataset<Row> bestPredictions = null;

        ClusteringEvaluator evaluator = new ClusteringEvaluator()
                .setFeaturesCol("features")
                .setPredictionCol("cluster")
                .setMetricName("silhouette");

        // Dò K từ 2 đến 10 (Bạn có thể tăng maxK nếu tập ảnh quá đa dạng)
        int maxK = 4;
        for (int k = 4; k <= maxK; k++) {
            GaussianMixture gmm = new GaussianMixture()
                    .setK(k)
                    .setFeaturesCol("features")
                    .setPredictionCol("cluster")
                    .setSeed(1L); // Fix seed để kết quả ổn định qua các lần chạy

            GaussianMixtureModel model = gmm.fit(featureData);
            Dataset<Row> predictions = model.transform(featureData);

            double silhouette = evaluator.evaluate(predictions);
            System.out.println("   - Thử nghiệm K = " + k + " -> Silhouette Score = " + silhouette);

            if (silhouette > bestSilhouette) {
                bestSilhouette = silhouette;
                bestK = k;
                bestModel = model;
                bestPredictions = predictions;
            }
        }

        System.out.println("=> K TỐI ƯU ĐƯỢC CHỌN LÀ: " + bestK + " (Score: " + bestSilhouette + ")");
        System.out.println("3. Đang phân loại ảnh vào các thư mục vật lý theo cụm tối ưu...");
        
        List<Row> results = bestPredictions.select("FileName", "cluster").collectAsList();

        for (Row row : results) {
            String fileName = row.getString(0);
            int clusterId = row.getInt(1);

            try {
                Path clusterDirPath = Paths.get(outputFolder, "Cluster_" + clusterId);
                if (!Files.exists(clusterDirPath)) {
                    Files.createDirectories(clusterDirPath);
                }

                Path sourcePath = Paths.get(inputFolder, fileName);
                Path targetPath = Paths.get(clusterDirPath.toString(), fileName);
                
                Files.copy(sourcePath, targetPath, StandardCopyOption.REPLACE_EXISTING);

            } catch (Exception e) {
                System.out.println("Lỗi khi copy file: " + fileName);
            }
        }

        System.out.println("============================================");
        System.out.println("HOÀN THÀNH! Hãy mở thư mục " + outputFolder + " để xem phép màu.");
        System.out.println("============================================");
        
        spark.stop();
    }
}