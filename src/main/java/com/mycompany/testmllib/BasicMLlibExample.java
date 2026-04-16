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

import org.apache.spark.ml.regression.LinearRegression;
import org.apache.spark.ml.regression.LinearRegressionModel;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.RowFactory;
import org.apache.spark.sql.types.*;

import java.util.Arrays;
import java.util.List;

public class BasicMLlibExample {
    public static void main(String[] args) {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        
        // 1. Khởi tạo Spark Session
        SparkSession spark = SparkSession.builder()
                .appName("Java Spark MLlib Seminar")
                .master("local[*]") // Chạy trên máy cục bộ
                .getOrCreate();

        // 2. Tạo dữ liệu giả lập: (Diện tích nhà, Giá tiền)
        List<Row> data = Arrays.asList(
                RowFactory.create(40.0, 120.0),
                RowFactory.create(50.0, 150.0),
                RowFactory.create(60.0, 185.0),
                RowFactory.create(100.0, 300.0),
                RowFactory.create(120.0, 350.0)
        );

        StructType schema = new StructType(new StructField[]{
                new StructField("DienTich", DataTypes.DoubleType, false, Metadata.empty()),
                new StructField("GiaTien", DataTypes.DoubleType, false, Metadata.empty())
        });

        Dataset<Row> rawData = spark.createDataFrame(data, schema);

        // 3. Tiền xử lý: MLlib yêu cầu các feature phải nằm trong 1 vector
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(new String[]{"DienTich"})
                .setOutputCol("features");

        Dataset<Row> finalData = assembler.transform(rawData).select("features", "GiaTien");

        // 4. Khởi tạo và Huấn luyện Model
        LinearRegression lr = new LinearRegression()
                .setLabelCol("GiaTien")
                .setFeaturesCol("features");

        LinearRegressionModel model = lr.fit(finalData);

        // 5. In kết quả Model
        System.out.println("Hệ số (Coefficients): " + model.coefficients());
        System.out.println("Sai số gốc (Intercept): " + model.intercept());

        // 6. Dự đoán thử một giá trị mới (Nhà 80m2)
        Dataset<Row> testData = spark.createDataFrame(Arrays.asList(
                RowFactory.create(80.0)
        ), new StructType(new StructField[]{
                new StructField("DienTich", DataTypes.DoubleType, false, Metadata.empty())
        }));

        Dataset<Row> testFinal = assembler.transform(testData);
        model.transform(testFinal).show();

        spark.stop();
    }
}