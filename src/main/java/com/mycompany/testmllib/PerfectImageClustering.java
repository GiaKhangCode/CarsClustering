/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package com.mycompany.testmllib;

/**
 *
 * @author SONY
 */
import org.apache.spark.ml.clustering.GaussianMixture;
import org.apache.spark.ml.clustering.GaussianMixtureModel;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.RowFactory;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructType;
import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;

public class PerfectImageClustering {
    static { nu.pattern.OpenCV.loadShared(); } // Nạp OpenCV

    public static void main(String[] args) {
        System.setProperty("hadoop.home.dir", "C:\\hadoop");
        String inputFolder = "C:\\Users\\SONY\\Documents\\NetBeansProjects\\TestMLLib\\data\\input_cars";
        String outputFolder = "C:\\Users\\SONY\\Documents\\NetBeansProjects\\TestMLLib\\data\\HSV_output_clusters";
        SparkSession spark = SparkSession.builder()
                .appName("Perfect HSV GMM Clustering")
                .master("local[*]")
                .getOrCreate();

        List<Row> hsvData = new ArrayList<>();
        File folder = new File(inputFolder);

        for (File file : folder.listFiles()) {
            if (file.isFile() && file.getName().endsWith(".jpg")) {
                // 1. Tách nền đơn giản bằng Masking vùng trung tâm (hoặc dùng GrabCut nếu máy mạnh)
                Mat src = Imgcodecs.imread(file.getAbsolutePath());
                if (src.empty()) continue;

                // 2. Chuyển đổi sang hệ màu HSV
                Mat hsvImg = new Mat();
                Imgproc.cvtColor(src, hsvImg, Imgproc.COLOR_BGR2HSV);

                // 3. Chỉ tính toán trên vùng trung tâm (loại bỏ nhiễu lề)
                int startX = (int) (hsvImg.cols() * 0.2);
                int startY = (int) (hsvImg.rows() * 0.2);
                Rect roi = new Rect(startX, startY, (int)(hsvImg.cols()*0.6), (int)(hsvImg.rows()*0.6));
                Mat centralRegion = new Mat(hsvImg, roi);

                // 4. Trích xuất giá trị trung bình H, S, V
                Scalar avgHsv = Core.mean(centralRegion);
                
                // Lưu vào danh sách (H, S, V) - H đại diện cho sắc thái màu
                hsvData.add(RowFactory.create(file.getName(), avgHsv.val[0], avgHsv.val[1], avgHsv.val[2]));
            }
        }

        StructType schema = new StructType()
                .add("FileName", "string")
                .add("H", "double").add("S", "double").add("V", "double");

        Dataset<Row> df = spark.createDataFrame(hsvData, schema);

        // Gom H, S, V thành vector features
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(new String[]{"H", "S", "V"})
                .setOutputCol("features");

        Dataset<Row> finalData = assembler.transform(df);

        // 5. Chạy GMM (Mô hình hỗn hợp Gaussian)
        GaussianMixture gmm = new GaussianMixture()
                .setK(4)
                .setPredictionCol("cluster");

        GaussianMixtureModel model = gmm.fit(finalData);
        Dataset<Row> predictions = model.transform(finalData).select("FileName", "cluster");

        // --- PHÂN LOẠI FILE VÀO THƯ MỤC ---
        System.out.println("4. Đang lưu ảnh vào các thư mục Cluster...");
        List<Row> results = predictions.select("FileName", "cluster").collectAsList();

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
                System.out.println("Lỗi copy file: " + fileName);
            }
        }
        spark.stop();
    }
}
