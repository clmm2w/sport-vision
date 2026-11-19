// Persistent local Windows speech process. The pipe carries IDs and UTF-8 base64 text.
using System;
using System.Collections.Generic;
using System.Speech.Synthesis;
using System.Text;

public static class SportVisionSpeech
{
    public static void Run()
    {
        try
        {
            using (var synth = new SpeechSynthesizer())
            {
                string voice = null;
                foreach (var installed in synth.GetInstalledVoices())
                {
                    if (!installed.Enabled || installed.VoiceInfo.Culture.TwoLetterISOLanguageName != "zh")
                        continue;
                    voice = installed.VoiceInfo.Name;
                    if (installed.VoiceInfo.Culture.Name == "zh-CN") break;
                }
                if (voice == null) throw new InvalidOperationException("未安装中文语音。");
                synth.SelectVoice(voice);
                synth.SetOutputToDefaultAudioDevice();
                synth.Rate = 1;
                var gate = new object();
                var prompts = new Dictionary<Prompt, int>();
                synth.SpeakCompleted += delegate(object sender, SpeakCompletedEventArgs e)
                {
                    lock (gate)
                    {
                        int id;
                        if (!prompts.TryGetValue(e.Prompt, out id)) return;
                        prompts.Remove(e.Prompt);
                        // Cancelling an obsolete cue is normal, not a failed speech engine.
                        Console.WriteLine(e.Error == null || e.Cancelled ? "DONE:" + id : "ERROR:" + id);
                        Console.Out.Flush();
                    }
                };
                Console.WriteLine("READY");
                Console.Out.Flush();
                string line;
                while ((line = Console.ReadLine()) != null)
                {
                    var parts = line.Split(new char[] { '\t' }, 3);
                    int id = int.Parse(parts[0]);
                    string text = Encoding.UTF8.GetString(Convert.FromBase64String(parts[1]));
                    synth.SpeakAsyncCancelAll();
                    if (text.Length == 0)
                    {
                        Console.WriteLine("DONE:" + id);
                        Console.Out.Flush();
                        continue;
                    }
                    // Only countdown digits use the faster rate. Ordinary cues
                    // and results keep their original pace, including after a stop.
                    synth.Rate = parts.Length == 3 ? int.Parse(parts[2]) : 1;
                    var prompt = new Prompt(text);
                    lock (gate) { prompts.Add(prompt, id); }
                    synth.SpeakAsync(prompt);
                }
                synth.SpeakAsyncCancelAll();
            }
        }
        catch
        {
            Console.WriteLine("ERROR");
            Console.Out.Flush();
        }
    }
}
