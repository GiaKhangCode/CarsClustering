/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 */

package com.mycompany.testmllib;

import org.apache.spark.sql.SparkSession;

/**
 *
 * @author SONY
 */

import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.ml.linalg.Vectors;
import org.apache.spark.ml.linalg.VectorUDT;
import org.apache.spark.sql.types.Metadata;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;
import java.util.Arrays;
import java.util.List;
import org.apache.spark.sql.RowFactory;

public class TestMLLib {
    public static void main(String[] args) {
        // 1. Khởi tạo SparkSession
        SparkSession spark = SparkSession.builder()
                .appName("Spark MLlib Test")
                .config("spark.master", "local[*]") // Chạy local
                .getOrCreate();

        // Tắt bớt Log dư thừa để dễ nhìn kết quả
        spark.sparkContext().setLogLevel("ERROR");

        System.out.println("=== Dang kiem tra Spark MLlib... ===");

        try {
            // 2. Tạo dữ liệu mẫu (Giả sử là các đặc trưng của một bông hoa hoặc sản phẩm)
            List<Row> data = Arrays.asList(
                RowFactory.create(1.0, Vectors.dense(1.0, 0.1, -1.0)),
                RowFactory.create(2.0, Vectors.dense(2.0, 1.1, 1.0)),
                RowFactory.create(3.0, Vectors.dense(3.0, 10.1, 3.0))
            );

            StructType schema = new StructType(new StructField[]{
                new StructField("id", org.apache.spark.sql.types.DataTypes.DoubleType, false, Metadata.empty()),
                new StructField("features", new VectorUDT(), false, Metadata.empty())
            });

            // 3. Tạo DataFrame
            Dataset<Row> df = spark.createDataFrame(data, schema);

            // 4. Hiển thị dữ liệu
            df.show();
            
            System.out.println("=== CHUC MUNG! Spark va MLlib da chay thanh cong! ===");

        } catch (Exception e) {
            System.err.println("Loi khi chay Spark: " + e.getMessage());
            e.printStackTrace();
        } finally {
            spark.stop();
        }
    }
}





