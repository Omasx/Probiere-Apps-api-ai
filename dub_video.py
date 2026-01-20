import whisper
import openai
import deepl
from googletrans import Translator
import edge_tts
from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_audioclips
from pydub import AudioSegment
import os
import argparse
from urllib.error import HTTPError
import asyncio
from dotenv import load_dotenv

load_dotenv()

def extract_audio(video_path, audio_path):
    """
    Extracts audio from a video file and saves it as an audio file.
    """
    try:
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_path)
        print(f"Audio extracted successfully and saved to {audio_path}")
        return True
    except Exception as e:
        print(f"Error extracting audio: {e}")
        return False

def transcribe_audio(audio_path):
    """
    Transcribes audio. Uses OpenAI Whisper API if a key is provided, otherwise falls back to the local model.
    """
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if openai_api_key and openai_api_key != "your_openai_api_key_here":
        try:
            print("Attempting transcription with OpenAI Whisper API...")
            client = openai.OpenAI(api_key=openai_api_key)
            with open(audio_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="verbose_json"
                )
            print("Audio transcribed successfully using OpenAI Whisper API.")
            return transcript.segments
        except Exception as e:
            print(f"Error with OpenAI Whisper API: {e}")
            print("Falling back to the local Whisper model.")

    # Fallback to local Whisper model
    try:
        print("Attempting transcription with local Whisper model...")
        # Using the "base" model; for better accuracy, "small", "medium", or "large" can be used.
        model = whisper.load_model("base")
        print("Local Whisper model loaded.")

        result = model.transcribe(audio_path, fp16=False) # fp16=False is safer for CPU execution
        print("Audio transcribed successfully with local model.")

        return result['segments']
    except Exception as e:
        print(f"Error transcribing audio with local Whisper model: {e}")
        return None

def translate_text(text, src_lang, dest_lang):
    """
    Translates text. Uses DeepL API if a key is provided, otherwise falls back to googletrans.
    """
    deepl_api_key = os.getenv("DEEPL_API_KEY")

    # DeepL has specific target language codes, e.g., 'EN-US', 'EN-GB'.
    # We'll simplify and use the base language code.
    if dest_lang.lower() == 'en':
        dest_lang = 'EN-US'

    if deepl_api_key and deepl_api_key != "your_deepl_api_key_here":
        try:
            translator = deepl.Translator(deepl_api_key)
            result = translator.translate_text(text, source_lang=src_lang.upper(), target_lang=dest_lang.upper())
            print("Text translated successfully using DeepL.")
            return result.text
        except Exception as e:
            print(f"Error with DeepL translation: {e}")
            print("Falling back to googletrans.")

    # Fallback to googletrans
    try:
        translator = Translator()
        translated_text = translator.translate(text, src=src_lang, dest=dest_lang).text
        print(f"Text translated successfully using googletrans.")
        return translated_text
    except Exception as e:
        print(f"Error translating text with googletrans: {e}")
        return None

async def text_to_speech(text, lang, output_audio_path):
    """
    Converts text to speech using Edge TTS for higher quality voices.
    """
    # This is an example voice. A full list can be found with `edge-tts --list-voices`.
    # For Arabic, 'ar-SA-HamedNeural' is a male voice.
    voice_map = {
        'ar': 'ar-SA-HamedNeural',
        'en': 'en-US-GuyNeural',
        'de': 'de-DE-ConradNeural'
    }
    voice = voice_map.get(lang, 'en-US-GuyNeural') # Default to English male voice

    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_audio_path)
        print(f"Text-to-speech conversion successful. Audio saved to {output_audio_path}")
        return True
    except Exception as e:
        print(f"Error in text-to-speech conversion with Edge TTS: {e}")
        return False

def combine_video_and_audio(video_path, audio_path, output_path):
    """
    Combines a video file with an audio file.
    """
    try:
        video_clip = VideoFileClip(video_path)
        audio_clip = AudioFileClip(audio_path)
        # Set the audio of the video clip to the new audio clip
        final_clip = video_clip.set_audio(audio_clip)
        # Write the result to a file
        final_clip.write_videofile(output_path, codec='libx264')
        print(f"Video and audio combined successfully. Output saved to {output_path}")
        return True
    except Exception as e:
        print(f"Error combining video and audio: {e}")
        return False

def speed_change(sound, speed=1.0):
    """Manually change the speed of an AudioSegment."""
    sound_with_altered_frame_rate = sound._spawn(sound.raw_data, overrides={
        "frame_rate": int(sound.frame_rate * speed)
    })
    return sound_with_altered_frame_rate.set_frame_rate(sound.frame_rate)

async def main():
    parser = argparse.ArgumentParser(description="A tool to dub videos from one language to another.")
    parser.add_argument("video_path", help="Path to the input video file.")
    parser.add_argument("output_path", help="Path to save the dubbed video file.")
    parser.add_argument("src_lang", help="Source language (e.g., 'en' for English).")
    parser.add_argument("dest_lang", help="Destination language (e.g., 'ar' for Arabic).")

    args = parser.parse_args()

    if not os.path.exists(args.video_path):
        print(f"Error: The file '{args.video_path}' does not exist.")
        return

    # Define intermediate file paths
    original_audio_path = "temp_original_audio.wav"
    final_audio_path = "temp_final_synced_audio.mp3"
    segment_audio_path = "temp_segment_audio.mp3"

    # List to hold temporary segment files for cleanup
    temp_files = [original_audio_path, final_audio_path, segment_audio_path]

    try:
        # Step 1: Extract audio from video
        if not extract_audio(args.video_path, original_audio_path):
            return

        # Step 2: Transcribe audio to text with timestamps
        transcription_segments = transcribe_audio(original_audio_path)
        if not transcription_segments:
            return

        # Step 3: Process each segment to create a synchronized audio track
        final_audio = AudioSegment.empty()
        last_end_time = 0.0

        for i, segment in enumerate(transcription_segments):
            start_time = segment['start']
            end_time = segment['end']
            original_text = segment['text']

            print(f"\nProcessing segment {i+1}/{len(transcription_segments)}: [{start_time:.2f}s -> {end_time:.2f}s] {original_text}")

            # 3a. Add silence for the gap between segments
            silence_duration = (start_time - last_end_time) * 1000  # in ms
            if silence_duration > 0:
                final_audio += AudioSegment.silent(duration=silence_duration)

            # 3b. Translate the text
            translated_text = translate_text(original_text, args.src_lang, args.dest_lang)
            if not translated_text:
                # If translation fails, add silence for the segment's duration
                segment_duration = (end_time - start_time) * 1000
                final_audio += AudioSegment.silent(duration=segment_duration)
                last_end_time = end_time
                continue

            print(f"Translated to: {translated_text}")

            # 3c. Convert translated text to speech
            if not await text_to_speech(translated_text, args.dest_lang, segment_audio_path):
                 # If TTS fails, add silence
                segment_duration = (end_time - start_time) * 1000
                final_audio += AudioSegment.silent(duration=segment_duration)
                last_end_time = end_time
                continue

            # 3d. Load the generated audio and adjust its speed
            new_audio_segment = AudioSegment.from_mp3(segment_audio_path)
            original_duration = (end_time - start_time) * 1000
            new_duration = len(new_audio_segment)

            if new_duration > 0 and original_duration > 0:
                speed_factor = new_duration / original_duration
                # We use a custom speed_change function as pydub's speedup can be buggy
                synced_segment = speed_change(new_audio_segment, speed=speed_factor)
                final_audio += synced_segment
            else:
                 # Add silence if there was an issue
                final_audio += AudioSegment.silent(duration=original_duration)

            last_end_time = end_time

        # Step 4: Export the final synchronized audio
        print("\nExporting the final synchronized audio track...")
        final_audio.export(final_audio_path, format="mp3")

        # Step 5: Combine the new audio with the original video
        print("Combining the new audio with the original video...")
        if not combine_video_and_audio(args.video_path, final_audio_path, args.output_path):
            return

        print("\nDubbing process completed successfully.")

    except HTTPError as e:
        if e.code == 429:
            print("\nError: Too many requests to the translation service.")
            print("This is a common issue with the googletrans library. Please try again later.")
        else:
            print(f"\nAn HTTP error occurred: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
    finally:
        # Clean up all intermediate files
        print("Cleaning up temporary files...")
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                os.remove(temp_file)


if __name__ == "__main__":
    asyncio.run(main())
