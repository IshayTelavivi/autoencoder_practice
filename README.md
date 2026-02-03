# Practice Autoencoder for Anomaly Detection
This repo contains some basic anomaly detection exercises using autoencoders. 

The purposes were:
- Understand the autoencoder concept
- Understand reconstruction-based anomaly detection
- Be able to analyse and interpret the autoencoder output
- Experiment with autoencoder networks, try out different parameters and outcomes.

I experimented with two exercises: 
- Signal autoencoder
- Text autoencoder
---
## Signal Autoencoder
For practicing the signal autoencoder I used a helicopters vibration signal data, taken form Kaggel: https://www.kaggle.com/datasets/nagasai524/anomaly-detection-in-helicopter
- Each sample is a sequence of 61440 timestamps of one minute from the helicopter sensors
- The train data comes as normal behaviour only
- Some of the input processsing I did was to compress the signal lenth to length of 6143 by taking chunk means, for a leaner network. Another processing element was to standardize the sequences, to make the training more stable

This is how the signal looks like (after reducing it to 6143):
<img width="796" height="300" alt="image" src="https://github.com/user-attachments/assets/6db85bcf-e9c2-4f26-acfa-b3724f9046a2" />

### Results
Before training, the training and validation error distribution looks similar:
<img width="643" height="242" alt="image" src="https://github.com/user-attachments/assets/24304d68-818d-472b-a53b-8a88e987f6c7" />

After the training we can see a clear separation between normal and anomaly samples in the test set:

<img width="268" height="260" alt="image" src="https://github.com/user-attachments/assets/4c7ee951-6de5-43a1-bac8-0f884c08ec0e" />

However, there was a group of False-Negative (the red bar on the left hand side) anomaly samples that got very low loss. This group requires further analysis to find a better separation from standard behavior:

<img width="248" height="248" alt="image" src="https://github.com/user-attachments/assets/ab6ad248-be48-4ed8-9033-ac688c609457" />

### Potential Next Steps
- Try the other type of downsampling the data other than the mean
- Although the autoencoder does not require a lot of samples, data augmentation can be used. However, this needs to be done very carefully, as we need to generate train data. So a preliminary exploration needs to take place, see the changes in mean and stv throughout the series. I Also need to explore the anomaly samples in the test data, to make better separation. Also, check specifically the ~35 False-Negative samples that got score like normal samples
- Change network design (number of layers in encoder, decoder, their size, size of the compression/latent layer)
- Change hyper parameters: dropout, learning rate, batch size etc.
- Different losses (Huber, Cosine similarity loss etc.)
- Try LSTM (for the sequence) as part of the autoencoder network
---
## Text Autoencoder
There are much better ways for text anomaly detection than autoencoder, such as similarity embeddings, contrastive learning etc. However, as part of my learning, I wanted to experiment with using an autoencoder in this use case.

I took the normal samples form a sport sentences dataset I originally generated for the SimCSE fine-tune. This is a 20K samples with sentences about sport, such as:
```
 ["Kevin De Bruyne breaks record with 58 tackles in playoff game",
  "Netherlands win ATP Finals in match point",
  "Mavericks defeats Jazz 126-80",
  "Emma Raducanu wins French Open title",
  "Stephen Curry breaks record with 29 blocks in crucial win",
  "Harry Kane wins Bundesliga tournament",
  "Rams win NFL Playoffs in playoffs",
  "Sadio Mane scored 47 crosses in Liverpool defeat",
  "Team USA advance to US Open after hard-fought victory",
  "Damian Lillard breaks record with 55 blocks in championship final"]
  ```

Anomaly sentences are of other domains, for example:
```
["The quantum computer solved the encryption puzzle in three microseconds",
  "Solar panels converted moonlight into electricity during the eclipse",
  "The microscope revealed bacteria dancing in perfect synchronization",
  "Artificial intelligence discovered a new mathematical theorem overnight",
  "The telescope detected radio waves from a distant galaxy",
  "Scientists grew vegetables in zero gravity conditions",
  "The particle accelerator created miniature black holes safely",
  "Researchers decoded dolphin language using machine learning algorithms",
  "The space station completed its thousandth orbit around Mars",
  "Laboratory mice learned to operate touchscreen computers"]
```

For embedding I used word2vec (`glove-wiki-gigaword-300`), as I intended to use static embedding, as opposed to SimCSE for instance. The idea was to use the embedding as "raw" as possible, so I do not enjoy the benefit of the contextual separation  and the semantics that exist in more advanced NLP models.

### Results
Before training, the training and validation error distribution looks similar:

<img width="629" height="245" alt="image" src="https://github.com/user-attachments/assets/79f3b54d-7f40-4511-8be4-da0357fb84ea" />

After training there is a good separation:

<img width="462" height="259" alt="image" src="https://github.com/user-attachments/assets/34f4e823-daf6-43dd-8ade-cd729268d37a" />











