import os
import torch
from ultralytics import YOLO
import cv2
import json

root=os.getcwd()

videos_model_path=os.path.join(root,"all_videos")

model = YOLO('yolov8m-pose.pt')

isVoid=False

def get_embedding_keypoints_from_video(video_path,n_frames):

    global isVoid

    cap=cv2.VideoCapture(video_path)

    video_length=cap.get(cv2.CAP_PROP_FRAME_COUNT)

    print(f"Video length: {video_length}")

    frame_step=int(video_length//n_frames)

    embeddings=[]

    time_step=(3/90) * frame_step

    old_keypoints=None

    ret=None

    count=0


    #while count < n_frames:
    for _ in range(n_frames):
        # if isVoid:
        #     ret,frame=cap.read()
        #else:
        for _ in range(frame_step):
            ret,frame=cap.read()
            frame_step=int(video_length//n_frames)


        if ret:
            results=model(frame,show=False,conf=0.64,stream=True)

            for result in results:

                detections=result.keypoints

                for detection in detections:
                    #print(count)
                    #print(detection)
                    
                    keypoints=detection.xy
                    #keypoints_norm=detection.xyn

                    # if len(detections) == 1 and 0 in keypoints.shape:
                    #     #isVoid=True
                    #     #frame_step-=1
                    #     embeddings.append(torch.zeros((68))) #34 de coordenadas y 34 de velocidades

                        
                    # elif not torch.all(keypoints == 0):
                    #     if old_keypoints is None:
                    #         tensors_velocity=torch.zeros_like(keypoints)
                    #     else:
                    #         tensors_velocity = torch.abs((keypoints - old_keypoints)/time_step)

                        #old_keypoints=keypoints
                        #new_tensor=torch.cat((keypoints_norm,tensors_velocity),dim=2)
                    #tensor_flatten=torch.flatten(new_tensor)

                    #embeddings.append(tensor_flatten)
                        #isVoid=False
                    #break


        count+=1



    new_format_embedding=torch.stack(embeddings,dim=1)

    return new_format_embedding.T

video_path=os.path.join(videos_model_path,"dejar","1","videos_01.mp4")

embeddings=get_embedding_keypoints_from_video(video_path=video_path,n_frames=15)

print(embeddings.shape)

# for activity in os.listdir(videos_model_path):
#     activity_path=os.path.join(videos_model_path,activity)

#     #embeddings_activity_path=os.path.join(videos_embeddings_path,activity)
#     #os.makedirs(embeddings_activity_path,exist_ok=True)

#     for video in os.listdir(activity_path):
#         video_name=video.split(".")[0]
#         new_format_video=f"{video_name}.json"
#         #print(video)
#         video_path=os.path.join(activity_path,video)
#         embeddings=get_embedding_keypoints_from_video(video_path=video_path,n_frames=15)


#         embedding_path=os.path.join(activity_path,new_format_video)

#         list_embedding=embeddings.tolist()

#         with open(embedding_path,'w') as json_file:
#             json.dump(list_embedding,json_file,indent=4)

#results=get_embedding_keypoints_from_video(video_path=video_path,n_frames=15)

# for result in results:
#     print(result)

#print(results.shape)

