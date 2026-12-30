# Two-minute screen recording

Before recording, run one prediction to load the model. Use a photo and short clip cleared for public sharing. Hide notifications and personal paths. The example scores below came from local testing. Describe what you actually see if you use different media.

## 0:00-0:15 | Show the app

Hi, I am Anirudh. I built a Streamlit app that checks photos and short videos for signs of face manipulation. I will show how it works and where its predictions can go wrong.

## 0:15-0:45 | Analyse a photo

Choose Image Detection, upload the photo and click Analyse image. Scroll to the crop.

MediaPipe finds each face and crops it. A pretrained vision transformer scores the whole photo and each face separately. The crop removes much of the background. In my test, the two views produced different labels. The app warns me to treat that result as inconclusive. Even when the labels agree, the model can still be wrong.

## 0:45-1:20 | Analyse a short video

Switch to Video Detection. Upload the clip, keep 10 frames and Maximum, then click Analyse video.

OpenCV samples ten frames across the clip. For each frame I keep the highest deepfake score among detected faces. The chart shows how that score changes over time. Maximum uses the largest value on this chart. In my test it was 24.12 percent, below the 50 percent threshold. The model predicted real, but that cannot prove the clip is genuine.

## 1:20-1:50 | Open the README results

I tested 53 genuine and 53 manipulated videos. Maximum gave the best accuracy of the three methods I compared, with 61 correct results out of 106. Four videos were inconclusive. The most important limitation is that the model detected only 22 of the 53 manipulated videos. It missed 29 and could not score two.

## 1:50-2:00 | Show the deployed URL

This is an experimental demo. The repository includes the pipeline, evaluation scores and instructions for running it locally.

After recording, check the audio and duration. Add the demo and deployed app links near the top of README.md, then test both links while signed out.
