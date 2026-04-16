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
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import static org.apache.spark.sql.functions.rand;

import java.util.ArrayList;
import java.util.List;

public class ImageClassificationRF {
    public static void main(String[] args) {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        
        // 0. SỬA LỖI WINDOWS HADOOP
        // Đảm bảo bạn đã tải winutils.exe và hadoop.dll vào thư mục C:\hadoop\bin
        System.setProperty("hadoop.home.dir", "C:\\hadoop");

        SparkSession spark = SparkSession.builder()
                .appName("MNIST Classification - Random Forest")
                .master("local[*]")
                .getOrCreate();

        // 1. Đọc dữ liệu (Đảm bảo đường dẫn file là chính xác, nên trỏ thẳng vào file .csv nếu có thể)
        Dataset<Row> df = spark.read().format("csv")
                .option("header", "true")
                .option("inferSchema", "true")
                .load("C:\\Users\\SONY\\Documents\\NetBeansProjects\\TestMLLib\\data"); 

        // 2. SỬA LỖI TÊN CỘT ĐỘNG
        // Lấy tất cả tên cột trong file CSV
        String[] allColumns = df.columns();
        List<String> featureColsList = new ArrayList<>();
        
        // Duyệt qua các cột, nếu không phải là cột "label" thì thêm vào danh sách features
        for (String colName : allColumns) {
            if (!colName.equalsIgnoreCase("label")) {
                featureColsList.add(colName);
            }
        }
        
        // Chuyển List thành Array cho VectorAssembler
        String[] featureCols = featureColsList.toArray(new String[0]);

        // Gom các cột thành 1 cột "features"
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(featureCols)
                .setOutputCol("features");

        Dataset<Row> data = assembler.transform(df).select("label", "features");

        // 3. Chia dữ liệu: 80% để train, 20% để test
        Dataset<Row>[] splits = data.randomSplit(new double[]{0.8, 0.2});
        Dataset<Row> trainingData = splits[0];
        Dataset<Row> testData = splits[1];

        // 4. Khởi tạo thuật toán Random Forest
        RandomForestClassifier rf = new RandomForestClassifier()
                .setLabelCol("label")
                .setFeaturesCol("features")
                .setNumTrees(20); 

        // 5. Huấn luyện (Train) mô hình
        System.out.println("Đang huấn luyện mô hình, vui lòng chờ...");
        RandomForestClassificationModel model = rf.fit(trainingData);

        // 6. Dự đoán trên tập dữ liệu Test
        Dataset<Row> predictions = model.transform(testData);

        // 7. Đánh giá độ chính xác (Accuracy)
        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol("label")
                .setPredictionCol("prediction")
                .setMetricName("accuracy");

        double accuracy = evaluator.evaluate(predictions);
        
        System.out.println("-------------------------------------------");
        System.out.println("Kết quả Seminar: ");
        System.out.println("Độ chính xác (Accuracy): " + (accuracy * 100) + "%");
        System.out.println("-------------------------------------------");

        // Sắp xếp ngẫu nhiên (rand) trước khi lấy 10 dòng đầu tiên
        System.out.println("Một vài dự đoán ngẫu nhiên từ mô hình:");
        predictions.orderBy(rand()).select("label", "prediction", "probability").show(10);

        spark.stop();
    }
}