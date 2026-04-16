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

public class AdvanceClusteringCars {
    public static void main(String[] args) {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        
        // --- CẤU HÌNH ĐƯỜNG DẪN ---
        System.setProperty("hadoop.home.dir", "C:\\hadoop");
        String inputFolder = "C:\\Users\\SONY\\Documents\\NetBeansProjects\\TestMLLib\\data\\input_cars";      // Thư mục chứa ảnh gốc
        String outputFolder = "C:\\Users\\SONY\\Documents\\NetBeansProjects\\TestMLLib\\data\\RGB_advance_output_clusters"; // Thư mục sẽ lưu ảnh sau phân cụm
        int soLuongMauCung = 4; // Bạn muốn gom thành mấy nhóm màu? (K=5)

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

                    // Sử dụng HashMap để đếm tần suất xuất hiện của các màu
                    java.util.HashMap<String, Integer> colorCounts = new java.util.HashMap<>();

                    // Chỉ quét các pixel nằm trong vùng trung tâm
                    for (int x = startX; x < endX; x++) {
                        for (int y = startY; y < endY; y++) {
                            int pixel = img.getRGB(x, y);
                            int r = (pixel >> 16) & 0xff;
                            int g = (pixel >> 8) & 0xff;
                            int b = (pixel) & 0xff;

                            // KỸ THUẬT 1: Lọc Pixel rác (Loại bỏ Đen tuyền và Trắng lóa)
                            // Bỏ qua nếu pixel quá tối (như lưới tản nhiệt, bóng râm)
                            if (r < 40 && g < 40 && b < 40) continue;
                            // Bỏ qua nếu pixel chói sáng (như kính chắn gió lóa nắng)
                            if (r > 240 && g > 240 && b > 240) continue;

                            // KỸ THUẬT 2: Lượng tử hóa màu (Color Quantization)
                            // Làm tròn màu theo bước nhảy 16 để gom các sắc thái na ná nhau về chung 1 mã
                            // Ví dụ: Đỏ (250, 10, 10) và Đỏ (245, 12, 12) sẽ cùng bị ép về mã "240,0,0"
                            int roundR = (r / 16) * 16;
                            int roundG = (g / 16) * 16;
                            int roundB = (b / 16) * 16;

                            String hexKey = roundR + "," + roundG + "," + roundB;
                            
                            // Tăng biến đếm cho màu này
                            colorCounts.put(hexKey, colorCounts.getOrDefault(hexKey, 0) + 1);
                        }
                    }

                    // KỸ THUẬT 3: Tìm Màu Chủ Đạo (Dominant Color)
                    String dominantColor = "128,128,128"; // Mặc định là xám nếu ảnh bị lỗi
                    int maxFrequency = 0;

                    for (java.util.Map.Entry<String, Integer> entry : colorCounts.entrySet()) {
                        if (entry.getValue() > maxFrequency) {
                            maxFrequency = entry.getValue();
                            dominantColor = entry.getKey();
                        }
                    }

                    // Tách chuỗi để lấy lại giá trị R, G, B của màu chủ đạo
                    String[] rgbParts = dominantColor.split(",");
                    double finalR = Double.parseDouble(rgbParts[0]);
                    double finalG = Double.parseDouble(rgbParts[1]);
                    double finalB = Double.parseDouble(rgbParts[2]);

                    // Đưa dữ liệu màu bản chất nhất vào danh sách huấn luyện
                    rawData.add(RowFactory.create(file.getName(), finalR, finalG, finalB));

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
