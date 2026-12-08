using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

// Usage: dotnet run -- [model.onnx] [video.mp4] [--headless] [--loop] [--conf 0.55]
//  Keys: N = dust noise | F = 2x belt speed | - / = conf threshold | ESC = quit

class Detection
{
    public Rect Box;
    public float Confidence;
    public int ClassId; // 0 = stone, 1 = contaminant
    public Point2f Center { get { return new Point2f(Box.X + Box.Width / 2f, Box.Y + Box.Height / 2f); } }
}

class Track
{
    public int Id;
    public Point2f P;
    public double T, Vy;
    public int Hits = 1, Missed;
    public bool Fired;
    public double Eta = double.NaN;
}

class Program
{
    const int S = 320;                 // model input size
    const int NozzleY = 270;           // virtual air-suction line
    const double ActuatorDelaySec = 0.03; // simulated valve open delay
    const float NmsIou = 0.45f;

    static void Main(string[] args)
    {
        string model = args.Length > 0 && !args[0].StartsWith("--") ? args[0] : "best.onnx";
        string video = args.Length > 1 && !args[1].StartsWith("--") ? args[1] : "test_stress.mp4";
        bool headless = args.Contains("--headless"), loop = args.Contains("--loop");
        float conf = 0.55f;
        int ci = Array.IndexOf(args, "--conf");
        if (ci >= 0 && ci + 1 < args.Length) conf = float.Parse(args[ci + 1], CultureInfo.InvariantCulture);

        if (!File.Exists(model)) { Console.WriteLine("Missing " + model + " (download sorter_assets.zip from the Colab notebook)"); return; }
        if (!File.Exists(video)) { Console.WriteLine("Missing " + video); return; }

        using var session = new InferenceSession(model);
        string inputName = session.InputMetadata.Keys.First();
        using var cap = new VideoCapture(video);
        double fps = cap.Fps > 1 ? cap.Fps : 30;
        using var writer = new VideoWriter("output_demo.mp4", FourCC.MP4V, fps, new Size(S, S));
        using var log = new StreamWriter("efficiency_log.csv");
        log.WriteLine("Frame,VideoTimeSec,InferenceMs,LoopFps,BeltSpeedPxPerSec,Stones,Contaminants,ActiveTracks,SuctionFired,MissedTotal,Noise,FastMode,Conf");

        var raw = new Mat(); var frame = new Mat();
        var rng = new Random();
        var buffer = new float[3 * S * S];
        var tracks = new List<Track>();
        var loopSw = new Stopwatch(); var inferSw = new Stopwatch();
        int nextId = 1, frameIdx = 0, ejected = 0, missed = 0;
        double flashUntil = -1;
        bool noise = false, fast = false;

        while (true)
        {
            loopSw.Restart();
            if (!cap.Read(raw) || raw.Empty())
            {
                if (!loop) break;
                cap.Set(VideoCaptureProperties.PosFrames, 0); tracks.Clear(); continue;
            }
            double t = cap.Get(VideoCaptureProperties.PosFrames) / fps; // video time (so 2x mode = 2x velocity)
            if (fast) cap.Grab();                                       // drop every 2nd frame => 2x belt speed
            frameIdx++;
            Cv2.Resize(raw, frame, new Size(S, S));

            if (noise) // synthetic factory dust: zero-mean-ish Gaussian noise
            {
                using var n = new Mat(frame.Size(), frame.Type());
                Cv2.Randn(n, Scalar.All(14), Scalar.All(20));
                Cv2.Add(frame, n, frame); Cv2.Subtract(frame, Scalar.All(14), frame);
            }

            // ---- inference ----
            inferSw.Restart();
            Preprocess(frame, buffer);
            var tensor = new DenseTensor<float>(buffer, new[] { 1, 3, S, S });
            using var results = session.Run(new[] { NamedOnnxValue.CreateFromTensor(inputName, tensor) });
            var dets = Parse(results.First().AsTensor<float>(), conf);
            inferSw.Stop();
            double inferMs = inferSw.Elapsed.TotalMilliseconds;

            // ---- tracking + velocity + timing ----
            var used = new HashSet<Track>();
            var matched = new List<KeyValuePair<Track, Detection>>();
            foreach (var d in dets.Where(x => x.ClassId == 1).OrderBy(x => x.Center.Y))
            {
                Track best = null; double bd = 70;
                foreach (var tr in tracks)
                {
                    if (used.Contains(tr) || d.Center.Y < tr.P.Y - 8) continue; // belt only moves down
                    double dist = Math.Sqrt(Math.Pow(d.Center.X - tr.P.X, 2) + Math.Pow(d.Center.Y - tr.P.Y, 2));
                    if (dist < bd) { bd = dist; best = tr; }
                }
                if (best == null) { best = new Track { Id = nextId++, P = d.Center, T = t }; tracks.Add(best); }
                else
                {
                    double dt = t - best.T;
                    if (dt > 0) { double v = (d.Center.Y - best.P.Y) / dt; best.Vy = best.Hits < 2 ? v : 0.6 * best.Vy + 0.4 * v; }
                    best.P = d.Center; best.T = t; best.Hits++; best.Missed = 0;
                }
                used.Add(best); matched.Add(new KeyValuePair<Track, Detection>(best, d));
            }
            foreach (var tr in tracks.Where(x => !used.Contains(x))) tr.Missed++;

            bool firedNow = false;
            double lead = inferMs / 1000.0 + ActuatorDelaySec; // latency compensation
            foreach (var kv in matched)
            {
                var tr = kv.Key; double vy = Math.Max(tr.Vy, 0);
                tr.Eta = vy > 1 ? (NozzleY - tr.P.Y) / vy - lead : double.NaN;
                // fire if the object WILL be at the nozzle by the time the valve opens
                // (predictive => no "skipped trigger band" bug at high speed)
                if (!tr.Fired && tr.P.Y + vy * lead >= NozzleY)
                {
                    tr.Fired = true; firedNow = true; ejected++; flashUntil = t + 0.25;
                }
            }
            foreach (var gone in tracks.Where(x => x.Missed > 6 || x.P.Y > S + 10).ToList())
            {
                if (!gone.Fired && gone.Hits >= 3) missed++; // contaminant left the frame un-ejected
                tracks.Remove(gone);
            }

            // ---- HUD ----
            Cv2.Line(frame, new Point(0, NozzleY), new Point(S, NozzleY), Scalar.Red, 2);
            Cv2.PutText(frame, "AIR SUCTION NOZZLE LINE", new Point(6, NozzleY - 6), HersheyFonts.HersheySimplex, 0.38, Scalar.Red, 1);
            foreach (var d in dets)
            {
                bool c = d.ClassId == 1; Scalar col = c ? Scalar.OrangeRed : Scalar.DeepSkyBlue;
                Cv2.Rectangle(frame, d.Box, col, 2);
                string label = c ? "CONTAMINANT " + d.Confidence.ToString("P0") : "Stone " + d.Confidence.ToString("P0");
                var m = matched.FirstOrDefault(k => k.Value == d);
                if (m.Key != null && !double.IsNaN(m.Key.Eta) && !m.Key.Fired)
                    label += " ETA " + Math.Max(0, m.Key.Eta * 1000).ToString("F0") + "ms";
                Cv2.PutText(frame, label, new Point(d.Box.X, Math.Max(12, d.Box.Y - 4)), HersheyFonts.HersheySimplex, 0.36, col, 1);
            }
            if (t <= flashUntil)
            {
                Cv2.Rectangle(frame, new Rect(5, 38, 215, 24), Scalar.LimeGreen, -1);
                Cv2.PutText(frame, "AIR SUCTION FIRED!", new Point(12, 55), HersheyFonts.HersheySimplex, 0.52, Scalar.Black, 2);
            }
            double belt = tracks.Where(x => x.Hits > 2).Select(x => x.Vy).DefaultIfEmpty(0).Average();
            double loopFps = 1000.0 / Math.Max(1, loopSw.Elapsed.TotalMilliseconds);
            Cv2.PutText(frame, string.Format("Infer {0:F1}ms | Belt {1:F0}px/s | Ejected {2} | Missed {3}", inferMs, belt, ejected, missed),
                new Point(6, 14), HersheyFonts.HersheySimplex, 0.36, Scalar.Yellow, 1);
            Cv2.PutText(frame, string.Format("Noise[N]:{0} Speed[F]:{1} Conf[-/=]:{2:F2}", noise ? "ON" : "OFF", fast ? "2x" : "1x", conf),
                new Point(6, 28), HersheyFonts.HersheySimplex, 0.36, Scalar.Yellow, 1);

            log.WriteLine(string.Join(",", frameIdx, t.ToString("F3", CultureInfo.InvariantCulture), inferMs.ToString("F2", CultureInfo.InvariantCulture),
                loopFps.ToString("F1", CultureInfo.InvariantCulture), belt.ToString("F1", CultureInfo.InvariantCulture),
                dets.Count(d => d.ClassId == 0), dets.Count(d => d.ClassId == 1), tracks.Count, firedNow, missed, noise, fast,
                conf.ToString("F2", CultureInfo.InvariantCulture)));
            writer.Write(frame);

            if (!headless)
            {
                using var big = new Mat(); Cv2.Resize(frame, big, new Size(S * 2, S * 2));
                Cv2.ImShow("NIKKO AI Foreign Substance Sorter (C# + ONNX)", big);
                int key = Cv2.WaitKey(Math.Max(1, (int)(1000 / fps - loopSw.Elapsed.TotalMilliseconds)));
                if (key == 27) break;
                if (key == 'n' || key == 'N') noise = !noise;
                if (key == 'f' || key == 'F') fast = !fast;
                if (key == '-') conf = Math.Max(0.05f, conf - 0.05f);
                if (key == '=' || key == '+') conf = Math.Min(0.95f, conf + 0.05f);
            }
        }
        Console.WriteLine("Done. Frames: {0} | Ejected: {1} | Missed: {2}", frameIdx, ejected, missed);
        Console.WriteLine("Wrote efficiency_log.csv and output_demo.mp4  (summarise: python analyze_log.py)");
    }

    static void Preprocess(Mat bgr, float[] buf)
    {
        using var f = new Mat();
        bgr.ConvertTo(f, MatType.CV_32FC3, 1.0 / 255.0);
        Mat[] ch = Cv2.Split(f); // B,G,R -> planar RGB
        try { for (int i = 0; i < 3; i++) Marshal.Copy(ch[2 - i].Data, buf, i * S * S, S * S); }
        finally { foreach (var c in ch) c.Dispose(); }
    }

    // YOLOv8 output: [1, 4+nc, N] = cx,cy,w,h (input pixels), class scores
    static List<Detection> Parse(Tensor<float> output, float confThresh)
    {
        int nc = output.Dimensions[1] - 4, n = output.Dimensions[2];
        float[] d = output.ToArray();
        var cand = new List<Detection>();
        for (int i = 0; i < n; i++)
        {
            int cls = 0; float score = 0;
            for (int c = 0; c < nc; c++) { float s = d[(4 + c) * n + i]; if (s > score) { score = s; cls = c; } }
            if (score < confThresh) continue;
            float cx = d[i], cy = d[n + i], w = d[2 * n + i], h = d[3 * n + i];
            cand.Add(new Detection { ClassId = cls, Confidence = score, Box = new Rect((int)(cx - w / 2), (int)(cy - h / 2), (int)w, (int)h) });
        }
        var keep = new List<Detection>();
        foreach (var c in cand.OrderByDescending(x => x.Confidence))
            if (keep.All(k => IoU(k.Box, c.Box) < NmsIou)) keep.Add(c);
        return keep;
    }

    static float IoU(Rect a, Rect b)
    {
        int x1 = Math.Max(a.Left, b.Left), y1 = Math.Max(a.Top, b.Top), x2 = Math.Min(a.Right, b.Right), y2 = Math.Min(a.Bottom, b.Bottom);
        int inter = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        int union = a.Width * a.Height + b.Width * b.Height - inter;
        return union > 0 ? (float)inter / union : 0f;
    }
}
