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

import org.apache.spark.ml.classification.RandomForestClassifier;
import org.apache.spark.ml.classification.RandomForestClassificationModel;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import static org.apache.spark.sql.functions.rand;
import static org.apache.spark.sql.functions.expr;

public class ClusterStressTest {
    public static void main(String[] args) {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        
        // Cấu hình Hadoop cho Windows (Giữ nguyên như bài trước)
        System.setProperty("hadoop.home.dir", "C:\\hadoop");

        // THAY ĐỔI MASTER Ở ĐÂY ĐỂ TEST
        // "local[1]"  -> Ép Spark chỉ chạy trên 1 nhân CPU (Giả lập Single Node yếu)
        // "local[*]"  -> Chạy trên toàn bộ nhân CPU của máy (Giả lập Cluster thu nhỏ)
        SparkSession spark = SparkSession.builder()
                .appName("Spark Performance Stress Test")
                .master("local[*]") 
                .config("spark.memory.offHeap.enabled","true")
                .config("spark.memory.offHeap.size","1g")
                .getOrCreate();

        System.out.println("1. Đang khởi tạo dữ liệu giả lập (Synthetic Data)...");
        
        // Tạo 3 triệu dòng dữ liệu
        long numRows = 100_000; 
        int numFeatures = 20;

        // Tạo cột nhãn (label) ngẫu nhiên là 0 hoặc 1
        Dataset<Row> df = spark.range(numRows).withColumn("label", expr("cast(rand() * 2 as int)"));

        // Tạo 20 cột đặc trưng (Feature) chứa các số thập phân ngẫu nhiên
        String[] featureCols = new String[numFeatures];
        for (int i = 0; i < numFeatures; i++) {
            String colName = "f" + i;
            df = df.withColumn(colName, rand());
            featureCols[i] = colName;
        }

        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(featureCols)
                .setOutputCol("features");

        Dataset<Row> data = assembler.transform(df).select("label", "features");

        // Cache dữ liệu vào RAM để việc đo thời gian Train được chính xác nhất
        // (Tách biệt thời gian tạo Data và thời gian Train Model)
        data.cache();
        data.count(); // Gọi action để kích hoạt cache
        System.out.println("-> Đã tạo xong " + numRows + " dòng dữ liệu!");

        // Khởi tạo Random Forest "Nặng"
        // Tăng số lượng cây (Trees) và độ sâu (Depth) để ép CPU phải làm việc hết công suất
        RandomForestClassifier rf = new RandomForestClassifier()
                .setLabelCol("label")
                .setFeaturesCol("features")
                .setNumTrees(50) 
                .setMaxDepth(10); 

        System.out.println("2. Bắt đầu huấn luyện mô hình Random Forest...");
        
        // Bắt đầu bấm giờ
        long startTime = System.currentTimeMillis();

        // Tiến hành Train
        RandomForestClassificationModel model = rf.fit(data);

        // Kết thúc bấm giờ
        long endTime = System.currentTimeMillis();
        long durationSeconds = (endTime - startTime) / 1000;

        System.out.println("-------------------------------------------");
        System.out.println("KẾT QUẢ ĐO LƯỜNG HIỆU NĂNG:");
        System.out.println("Thời gian huấn luyện: " + durationSeconds + " giây.");
        System.out.println("-------------------------------------------");

        spark.stop();
    }
}
