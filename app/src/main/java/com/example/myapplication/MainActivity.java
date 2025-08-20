package com.example.myapplication;


import android.app.Activity;
import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.os.Build;
import android.os.Bundle;
import android.os.Debug;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.EditText;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;

import org.json.JSONException;
import org.opencv.android.OpenCVLoader;
import org.opencv.android.CameraBridgeViewBase;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import com.example.myapplication.ml.DrowsyDetectionGru;
import com.jjoe64.graphview.GraphView;
import com.jjoe64.graphview.series.DataPoint;
import com.jjoe64.graphview.series.LineGraphSeries;

import android.os.AsyncTask;

import org.json.JSONObject;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.BufferedReader;
import java.io.BufferedWriter;

import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.net.Socket;


public class MainActivity extends AppCompatActivity {
    private GraphView graph;
    private LineGraphSeries<DataPoint> series;
    private List<BlinkData> blinkDataList;
    private boolean isSimulating = true;

    private Handler handler = new Handler();

    private int elapsedTime = 0;
    private static final int CAMERA_REQUEST_CODE = 1;
    private MjpegView mjpegView;
    private String POST_URL = "192.168.194.39";
    private int serverPort = 1024;
    private Socket socket;
    private PrintWriter output;
    private BufferedReader input;
    private boolean isConnected = false;
    private Handler labelHandler = new Handler();
    private int frameCounter = 0;
    private boolean tutupDetected = false;
    private int consecutiveBukaCount = 0;
    private int blink = 0;
    private List<Long> blinkTimestamps = new ArrayList<>();
    private long startTime;
    private long totalInferenceTime = 0;
    private int inferenceCount = 0;
    private String currentLabel = "buka"; // Default label
    private String drowsinessStatus;
    private List<DataPoint> blinkRateDataPoints = new ArrayList<>();
    private List<DataPoint> blinkDataPoints = new ArrayList<>();
    private Runnable labelRunnable;
    private EditText ipAddressInput;
    private String ipAddress;
    private String receivedLabel = "buka";
    private float receivedState = 1.0f;
    private DrowsyDetectionGru model; // TFLite model instance
    private static final int WINDOW_SIZE = 450; // Model expects input of 450 frames
    private static final String[] LABELS = {"Awake", "Drowsy", "Asleep"}; // Classification labels
    private float[][][] eyeData = new float[1][WINDOW_SIZE][1];

    private Handler performanceHandler = new Handler();
    private Runnable performanceRunnable;

    static {
        if (OpenCVLoader.initDebug()) {
            Log.d("opencv", "OpenCV is Loaded");
        } else {
            Log.d("opencv", "OpenCV failed to load");
        }
    }

    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.landing_page); // Change to the landing page layout

        startPerformanceMonitoring();

        // Find the button
        Button getStartedButton = findViewById(R.id.getstarted);

        try {
            model = DrowsyDetectionGru.newInstance(this);
            Log.d("Drowsiness Detection", "TFLite model loaded successfully");
        } catch (IOException e) {
            Log.e("Drowsiness Detection", "Error loading TFLite model", e);
            return;
        }

        // Set click listener for the button
        getStartedButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                // Navigate to the next screen
                homepage();
            }
        });
    }

    private void startPerformanceMonitoring() {
        performanceRunnable = new Runnable() {
            @Override
            public void run() {
                try {
                    // Memory usage
                    ActivityManager activityManager = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
                    int pid = android.os.Process.myPid();
                    Debug.MemoryInfo[] memoryInfoArray = activityManager.getProcessMemoryInfo(new int[]{pid});
                    Debug.MemoryInfo memoryInfo = memoryInfoArray[0];

                    int totalPss = memoryInfo.getTotalPss(); // in KB
                    int dalvikPss = memoryInfo.dalvikPss;
                    int nativePss = memoryInfo.nativePss;
                    int otherPss = memoryInfo.otherPss;

                    // CPU usage (app-level)
                    long cpuTimeMillis = SystemClock.elapsedRealtime();

                    Log.d("PerformanceMonitor", "Memory (KB): Total=" + totalPss + ", Dalvik=" + dalvikPss + ", Native=" + nativePss + ", Other=" + otherPss);
                    Log.d("PerformanceMonitor", "Elapsed time since boot: " + cpuTimeMillis + " ms");

                } catch (Exception e) {
                    Log.e("PerformanceMonitor", "Error collecting performance data", e);
                }

                // Repeat every 5 seconds
                performanceHandler.postDelayed(this, 5000);
            }
        };

        performanceHandler.post(performanceRunnable);
    }

    private void homepage() {  //Dashboard Graphic Drowsy
        setContentView(R.layout.homepage);

        // Find the ImageView
        ImageView drowsyImageView = findViewById(R.id.drowsy);

        View textView = findViewById(R.id.text);

        ipAddressInput = findViewById(R.id.ipinput);
        Button connectButton = findViewById(R.id.ip_button);

        connectButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                ipAddress = ipAddressInput.getText().toString().trim();
                if (!ipAddress.isEmpty()) {
                    POST_URL = ipAddress;
                    // Start the communication task
                    new ConnectTask(new OnConnectedListener() {
                        @Override
                        public void onConnected() {
                            new SendDataTask().executeOnExecutor(AsyncTask.THREAD_POOL_EXECUTOR);
                        }

                        @Override
                        public void onConnectionFailed() {
                            Log.e("HTTP", "Connect failed");
                        }
                    }).executeOnExecutor(AsyncTask.THREAD_POOL_EXECUTOR);
                    Log.d("HTTP", "Connect Task initiated with IP: " + POST_URL);
                } else {
                    Toast.makeText(MainActivity.this, "Please enter a valid IP address", Toast.LENGTH_SHORT).show();
                }
            }
        });
        // Set click listener for the ImageView
        drowsyImageView.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                startSimulation(); // Panggil metode startSimulation saat ImageView diklik
            }
        });

        // Find the GraphView
        graph = findViewById(R.id.graph);

        // Clear existing data from graph
        graph.removeAllSeries();

        ImageView settingsButton = findViewById(R.id.settings_button);
        settingsButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                Intent intent = new Intent(MainActivity.this, SettingsActivity.class);
                startActivity(intent);
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == CAMERA_REQUEST_CODE && resultCode == Activity.RESULT_OK) {
            if (data != null) {
                String streamUrl = data.getStringExtra("STREAM_URL");
                if (streamUrl != null) {
                    updateCameraView(streamUrl);
                }
            }
        } else {
            Toast.makeText(this, "Camera initialization failed", Toast.LENGTH_SHORT).show();
        }
    }

    private void updateCameraView(String streamUrl) {
        mjpegView.startStream(streamUrl);
    }

    private class ConnectTask extends AsyncTask<Void, Void, Boolean> {
        private OnConnectedListener onConnectedListener;

        public ConnectTask(OnConnectedListener onConnectedListener) {
            this.onConnectedListener = onConnectedListener;
        }

        @Override
        protected Boolean doInBackground(Void... voids) {
            Log.d("HTTP", "Trying to connect socket");
            try {
                socket = new Socket(POST_URL, serverPort);
                Log.d("socket", "socket: " + socket);
                output = new PrintWriter(new BufferedWriter(new OutputStreamWriter(socket.getOutputStream())), true);
                Log.d("output", "output: " + output);
                input = new BufferedReader(new InputStreamReader(socket.getInputStream()));
                Log.d("input", "input: " + input);
                isConnected = true;

                Log.d("HTTP", "Connected to server");

                // Continuously listen for data from the server
                new Thread(new ReceiveDataTask()).start();
                return true;
            } catch (IOException e) {
                e.printStackTrace();
                Log.e("HTTP", "Error: " + e.getMessage(), e);
                return false;
            }
        }
        protected void onPostExecute(Boolean success) {
            if (success) {
                onConnectedListener.onConnected();
            } else {
                onConnectedListener.onConnectionFailed();
            }
        }
    }

    public interface OnConnectedListener {
        void onConnected();

        void onConnectionFailed();
    }

    private class ReceiveDataTask implements Runnable {
        @Override
        public void run() {
            try {
                while (isConnected) {
                    String receivedData;
                    while ((receivedData = input.readLine()) != null) {
                        try {
                            JSONObject jsonReceived = new JSONObject(receivedData);
                            // Handle received JSON data
                            handleReceivedData(jsonReceived);
                        } catch (JSONException e) {
                            Log.e("HTTP", "JSON Error: " + e.getMessage());
                        }
                    }
                }
            } catch (IOException e) {
                e.printStackTrace();
                Log.e("HTTP", "Error receiving data: " + e.getMessage(), e);
            }
        }
    }

    private void handleReceivedData(final JSONObject jsonReceived) {
        // Update UI based on received data
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                // Example: Update a TextView with received data
//                Log.d("HTTP", "Received: " + jsonReceived.toString());
                TextView textView = findViewById(R.id.text);
                try {
                    String label = jsonReceived.getString("label");
                    double confidence = jsonReceived.getDouble("confidence");
                    float eye_state = (float) jsonReceived.getDouble("eye_state");
                    receivedLabel = label;
                    receivedState = eye_state;
                    textView.setText("Label: " + label + ", Confidence: " + confidence + "eye_state: " + eye_state);
                    Log.d("HTTP", "Received: " + jsonReceived.toString());
                } catch (JSONException e) {
                    e.printStackTrace();
                }
            }
        });
    }
    private class SendDataTask extends AsyncTask<Void, Void, Void> {
        private boolean running = true; // Flag to control continuous sending
        @Override
        protected Void doInBackground(Void... voids) {
            Log.d("HTTP", "Executing SendDataTask");

            while (running) { // Continuous loop
                try {
                    // Check if the socket and output stream are initialized
                    if (socket == null || socket.isClosed() || output == null) {
                        Log.e("HTTP", "Socket or output stream is not initialized or closed. Attempting to reconnect...");
                        reconnect();
                        return null; // Exit the current send attempt
                    }

                    // Fetch the latest drowsinessStatus
                    String currentDrowsinessStatus = drowsinessStatus;

                    if (currentDrowsinessStatus != null && !currentDrowsinessStatus.isEmpty()) {
                        JSONObject jsonToSend = new JSONObject();
                        jsonToSend.put("drowsinessStatus", currentDrowsinessStatus);
                        String jsonString = jsonToSend.toString();

                        Log.d("Sent", "Trying to send: " + jsonString);

                        output.println(jsonString);
                        output.flush();

                        Log.d("Sent", "Sent: " + jsonString);
                    }

                    // Sleep for a specified interval before sending the next message
                    Thread.sleep(1000); // Adjust the interval as needed
                } catch (JSONException e) {
                    Log.e("HTTP", "JSONException: " + e.getMessage());
                    e.printStackTrace();
                } catch (Exception e) {
                    Log.e("HTTP", "Error sending data: " + e.getMessage());
                    e.printStackTrace();
                }
            }
            return null;
        }

        public void stopSending() {
            running = false; // Method to stop continuous sending
        }

        private void reconnect() {
            new ConnectTask(new OnConnectedListener() {
                @Override
                public void onConnected() {
                    Log.d("HTTP", "Reconnected to server.");
                    new SendDataTask().executeOnExecutor(AsyncTask.THREAD_POOL_EXECUTOR);
                }

                @Override
                public void onConnectionFailed() {
                    Log.e("HTTP", "Reconnection failed.");
                }
            }).executeOnExecutor(AsyncTask.THREAD_POOL_EXECUTOR);
        }
    }

    private void startSimulation() {
        // Set isSimulating to true
        isSimulating = true;

        // Clear existing data from graph, if any
        graph.removeAllSeries();

        // Initialize data list
        blinkDataList = new ArrayList<>();

        startTime = System.currentTimeMillis();

        handler = new Handler();
        labelRunnable = new Runnable() {
            @Override
            public void run() {
                // Generate new data for the graph every second
                if (isSimulating) {
                    processImage(); // Process the image with the latest label
                    labelHandler.postDelayed(this, 50); // Generate a new label every 50ms
                } else {
                    labelHandler.removeCallbacks(this);
                }
            }
        };
        labelHandler.post(labelRunnable);
    }
    private Runnable processImage() {

        if (model == null) {
            Log.e("Drowsiness Detection", "Model is not initialized yet!");
        }

        // Auto-generate labels
        float eyeState = receivedState;
        elapsedTime++;

        Log.d("opencv", "Using data eye state: " + eyeState);
        Log.d("Drowsiness Detection", "Running inference...");

        for (int i = 0; i < WINDOW_SIZE - 1; i++) {
            eyeData[0][i][0] = eyeData[0][i + 1][0];
        }

        eyeData[0][WINDOW_SIZE - 1][0] = eyeState;
        Log.e("Drowsiness Detection", "eye data: " + Arrays.deepToString(eyeData[0]));

        ByteBuffer byteBuffer = convertToByteBuffer(eyeData[0]);

        // Create TensorBuffer input
        TensorBuffer inputFeature0 = TensorBuffer.createFixedSize(new int[]{1, 450, 1}, DataType.FLOAT32);
        inputFeature0.loadBuffer(byteBuffer);

        // Start measuring inference time
        long inferenceStart = SystemClock.elapsedRealtime();

        // Run inference
        DrowsyDetectionGru.Outputs outputs = model.process(inputFeature0);
        TensorBuffer outputFeature0 = outputs.getOutputFeature0AsTensorBuffer();

        // End measuring inference time
        long inferenceEnd = SystemClock.elapsedRealtime();
        long inferenceTime = inferenceEnd - inferenceStart;

        // Update performance tracking variables
        totalInferenceTime += inferenceTime;
        inferenceCount++;

        // Log inference time per frame
        Log.d("Performance", "Inference Time per Frame: " + inferenceTime + " ms");

        // Calculate FPS
        long elapsed = SystemClock.elapsedRealtime() - startTime;
        float fps = (inferenceCount * 1000f) / elapsed;

        // Log FPS and average latency
        if (inferenceCount % 10 == 0) { // Log every 10 frames
            float avgLatency = (float) totalInferenceTime / inferenceCount;
            Log.i("Performance", "Average Inference Latency: " + avgLatency + " ms");
            Log.i("Performance", "Approximate FPS: " + fps + " frames/sec");
        }

        Log.d("Drowsiness Detection", "DataType: " + inputFeature0.getDataType());
        int outputSize = outputFeature0.getFloatArray().length;
        Log.d("Drowsiness Detection", "Output size: " + outputSize);

        float[] predictions = outputFeature0.getFloatArray();
        // Get prediction
        int predictedClass = argmax(outputFeature0.getFloatArray());
        Log.d("Drowsiness Detection", "Predictions: " + Arrays.toString(predictions));
        Log.d("Drowsiness Detection", "Predicted class: " + LABELS[predictedClass]);


        runOnUiThread(() -> {
            TextView blinkTextView = findViewById(R.id.blinktext); // Assuming you have a TextView with this ID
            blinkTextView.setText(String.format("Drowsiness: %s", LABELS[predictedClass]));
        });

        plotData();
//        frameCounter++;
        updateImageView(drowsinessStatus);
        return null;
    }

    private ByteBuffer convertToByteBuffer(float[][] inputData) {
        ByteBuffer buffer = ByteBuffer.allocateDirect(WINDOW_SIZE * 4); // 4 bytes per float
        buffer.order(ByteOrder.nativeOrder());
        for (float[] value : inputData) {
            buffer.putFloat(value[0]);
        }
        return buffer;
    }
    private int argmax(float[] array) {
        int maxIndex = 0;
        float maxValue = array[0];
        for (int i = 1; i < array.length; i++) {
            if (array[i] > maxValue) {
                maxValue = array[i];
                maxIndex = i;
            }
        }
        return maxIndex;
    }

    private void stopSimulation() {
        isSimulating = false;
        handler.removeCallbacksAndMessages(null);
        labelHandler.removeCallbacksAndMessages(null);
        if (blinkDataList != null) {
            blinkDataList.clear();
        }
        if (blinkTimestamps != null) {
            blinkTimestamps.clear();
        }
        frameCounter = 0;
        consecutiveBukaCount = 0;
        blink = 0;
        elapsedTime = 0;
        Log.d("opencv", "Simulation stopped and data reset.");
    }

    private void updateImageView(String drowsinessStatus) {

        // Update the image based on the drowsiness status
        ImageView drowsyImageView = findViewById(R.id.drowsy);
        if ("Normal".equals(drowsinessStatus)) {
            drowsyImageView.setImageResource(R.drawable.drowsyg);
        } else if ("Unhealthy".equals(drowsinessStatus)) {
            drowsyImageView.setImageResource(R.drawable.drowsyc);
        } else if("MicroSleep".equals(drowsinessStatus)){ // Calculating or any other status
            drowsyImageView.setImageResource(R.drawable.drowsyr);
        }
    }
    private void addBlinkDataPoint(int time) {
        blinkDataPoints.add(new DataPoint(time, 1));
        blinkDataPoints.add(new DataPoint(time + 1, 0)); // Immediately down
        plotData();
    }

    private void plotData() {
        // Clear existing series from the graph
        graph.removeAllSeries();

        // Ensure data points are in ascending order and fill gaps with zeroes
//        List<DataPoint> sortedBlinkDataPoints = new ArrayList<>();
        List<DataPoint> sortedBlinkRateDataPoints = new ArrayList<>();
        for (int i = 0; i <= elapsedTime; i++) {
//            sortedBlinkDataPoints.add(new DataPoint(i, 0)); // Fill with zeroes by default
            sortedBlinkRateDataPoints.add(new DataPoint(i, 0)); // Fill with zeroes by default
        }

        for (DataPoint dp : blinkRateDataPoints) {
            int index = (int) dp.getX();
            if (index >= 0 && index < sortedBlinkRateDataPoints.size()) {
                sortedBlinkRateDataPoints.set(index, dp);
            }
        }
        // Create new series with blink data points and blink rate data points
//        LineGraphSeries<DataPoint> blinkSeries = new LineGraphSeries<>(sortedBlinkDataPoints.toArray(new DataPoint[0]));
        LineGraphSeries<DataPoint> blinkRateSeries = new LineGraphSeries<>(sortedBlinkRateDataPoints.toArray(new DataPoint[0]));

        // Add the new series to the graph
//        graph.addSeries(blinkSeries);
        graph.addSeries(blinkRateSeries);

        // Customize graph viewport, labels, etc.
        graph.getViewport().setScalable(true);
        graph.getViewport().setScrollable(true);
        graph.getViewport().setXAxisBoundsManual(true);
        graph.getViewport().setMinX(0); // Start from the beginning
        graph.getViewport().setMaxX(elapsedTime); // Show up to the current time
        graph.getViewport().setYAxisBoundsManual(true);
        graph.getViewport().setMinY(0);
        graph.getViewport().setMaxY(20); // Adjust the max Y value as needed to accommodate blink rate
    }

    private DataPoint[] getDataPoints(long startTime, long endTime) {
        List<DataPoint> dataPoints = new ArrayList<>();

        // Iterate through blink data and add data points within the specified time window
        for (BlinkData data : blinkDataList) {
            if (data.getSecond() >= startTime && data.getSecond() <= endTime) {
                DataPoint dataPoint = new DataPoint(data.getSecond(), data.getBlinkCount());
                dataPoints.add(dataPoint);
                // Log the second and blink data for each data point
                Log.d("DataPoints", "Second: " + data.getSecond() + ", Blink count: " + data.getBlinkCount());
            }
        }

        return dataPoints.toArray(new DataPoint[0]);
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (mjpegView != null) {
            mjpegView.stopStream();
        }
    }
    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (model != null) {
            model.close(); // Release model resources
        }
        handler.removeCallbacks(labelRunnable);
    }
}
