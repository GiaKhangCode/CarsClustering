/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package com.mycompany.testmllib;

/**
 *
 * @author SONY
 */
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;

import org.apache.spark.ml.clustering.KMeans;
import org.apache.spark.ml.clustering.KMeansModel;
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
import org.apache.spark.ml.clustering.GaussianMixture;
import org.apache.spark.ml.clustering.GaussianMixtureModel;

public class AutoImageSorter {
    public static void main(String[] args) {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        
        // --- CẤU HÌNH ĐƯỜNG DẪN ---
        System.setProperty("hadoop.home.dir", "C:\\hadoop");
        String inputFolder = "C:\\Users\\SONY\\Documents\\NetBeansProjects\\TestMLLib\\data\\input_cars";      // Thư mục chứa ảnh gốc
        String outputFolder = "C:\\Users\\SONY\\Documents\\NetBeansProjects\\TestMLLib\\data\\RGB_output_clusters_v5"; // Thư mục sẽ lưu ảnh sau phân cụm
        int soLuongMauCung = 7; // Bạn muốn gom thành mấy nhóm màu? (K=5)

        SparkSession spark = SparkSession.builder()
                .appName("Auto Image Sorter")
                .master("local[*]")
                .getOrCreate();

        System.out.println("1. Đang đọc và phân tích màu sắc các tấm ảnh...");
        List<Row> rawData = new ArrayList<>();
        File folder = new File(inputFolder);
        File[] listOfFiles = folder.listFiles();

        if (listOfFiles == null) {
            System.out.println("Không tìm thấy thư mục ảnh đầu vào!");
            return;
        }

        // Đọc từng ảnh và trích xuất RGB
        for (File file : listOfFiles) {
            if (file.isFile() && (file.getName().endsWith(".jpg") || file.getName().endsWith(".png"))) {
                try {
                    BufferedImage img = ImageIO.read(file);
                    if (img == null) continue; // Bỏ qua ảnh lỗi

                    int width = img.getWidth();
                    int height = img.getHeight();

                    // Tính toán tọa độ vùng trung tâm (Bỏ qua 25% mỗi cạnh)
                    int startX = (int) (width * 0.25);
                    int endX = (int) (width * 0.75);
                    int startY = (int) (height * 0.25);
                    int endY = (int) (height * 0.75);

                    int centerPixels = (endX - startX) * (endY - startY);
                    long sumR = 0, sumG = 0, sumB = 0;

                    // Chỉ quét các pixel nằm trong vùng trung tâm
                    for (int x = startX; x < endX; x++) {
                        for (int y = startY; y < endY; y++) {
                            int pixel = img.getRGB(x, y);
                            sumR += (pixel >> 16) & 0xff;
                            sumG += (pixel >> 8) & 0xff;
                            sumB += (pixel) & 0xff;
                        }
                    }

                    // Giá trị trung bình của từng kênh màu
                    double avgR = (double) sumR / centerPixels;
                    double avgG = (double) sumG / centerPixels;
                    double avgB = (double) sumB / centerPixels;

                    // Đưa dữ liệu vào danh sách (Tên file, R, G, B)
                    rawData.add(RowFactory.create(file.getName(), avgR, avgG, avgB));

                } catch (Exception e) {
                    System.out.println("Lỗi đọc file: " + file.getName());
                }
            }
        }

        // 2. Chuyển dữ liệu thành Spark DataFrame
        StructType schema = new StructType(new StructField[]{
                new StructField("FileName", DataTypes.StringType, false, Metadata.empty()),
                new StructField("R", DataTypes.DoubleType, false, Metadata.empty()),
                new StructField("G", DataTypes.DoubleType, false, Metadata.empty()),
                new StructField("B", DataTypes.DoubleType, false, Metadata.empty())
        });

        Dataset<Row> df = spark.createDataFrame(rawData, schema);

        // 3. Chuẩn bị đặc trưng (Features) cho K-Means
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(new String[]{"R", "G", "B"})
                .setOutputCol("features");

        Dataset<Row> featureData = assembler.transform(df);

        System.out.println("2. Bắt đầu huấn luyện Gaussian Mixture Model (GMM)...");
        GaussianMixture gmm = new GaussianMixture()
                .setK(soLuongMauCung)
                .setFeaturesCol("features")
                .setPredictionCol("cluster");

        GaussianMixtureModel model = gmm.fit(featureData);
        Dataset<Row> predictions = model.transform(featureData);

        System.out.println("3. Đang phân loại ảnh vào các thư mục vật lý...");
        
        // Lấy danh sách kết quả về chương trình Java để xử lý File
        List<Row> results = predictions.select("FileName", "cluster").collectAsList();

        for (Row row : results) {
            String fileName = row.getString(0);
            int clusterId = row.getInt(1);

            try {
                // Tạo thư mục Cluster nếu chưa có (Ví dụ: C:\data\output_clusters\Cluster_0)
                Path clusterDirPath = Paths.get(outputFolder, "Cluster_" + clusterId);
                if (!Files.exists(clusterDirPath)) {
                    Files.createDirectories(clusterDirPath);
                }

                // Copy ảnh từ thư mục gốc sang thư mục Cluster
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