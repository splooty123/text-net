#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <windows.h>

#include "neural_net.h"

#define MAX_WORDS 14
#define MAX_SENTENCES 8

float* word_to_float(const char* a) {
    int len = (int)strlen(a);
    if (len > 32) len = 32;
    float* ret = malloc(sizeof(float) * 32);
    if (!ret)exit(1);

    for (int i = 0; i < 32; i++) {
        if (i < len) {
            ret[i] = (float)a[i] / 128.0f;
        }
        else {
            ret[i] = 0.0f;
        }
    }
    return ret;
}

char* float_to_word(const float* a) {
    char* ret = malloc(sizeof(float) * 32);
    if (!ret)exit(1);
    for (int i = 0; i < 32; i++) {
        ret[i] = (char)(a[i] * 128);
    }
    return ret;
}

int main() {
    FILE* f = fopen("words.txt", "r");
    if (!f) {
        printf("could not open words.txt\n");
        return 1;
    }

    char buffer[MAX_WORDS * 16];
    char* words[MAX_WORDS] = { 0 };
    int count = 0;

    size_t n = fread(buffer, 1, sizeof(buffer) - 1, f);
    buffer[n] = '\0';
    fclose(f);

    char* tok = strtok(buffer, "\n\r");
    while (tok && count < MAX_WORDS) {
        words[count] = malloc(strlen(tok) + 1);
        strcpy(words[count], tok);
        count++;
        tok = strtok(NULL, "\n\r");
    }

    neural_net word_autoencoder;
    neural_net_init(&word_autoencoder, 5, (unsigned int[]) { 32, 128, 16, 128, 32 });

    float error = 1.0f;
    while (error > 0.0000005f) {
        error = 0.0f;
        for (int i = 0; i < count; i++) {
            float* word_float = word_to_float(words[i]);
            forward_prop(&word_autoencoder, word_float);
            error += backward_prop(&word_autoencoder, word_float, 0.005f);
            free(word_float);
        }
        
        printf("\033[1;1H");
        
        printf("%s\n", words[15]);
        float* test_float = word_to_float(words[15]);
        forward_prop(&word_autoencoder, test_float);
        char* test_word = float_to_word(get_layer(&word_autoencoder, word_autoencoder.size - 1));
        printf("%s\n", test_word);
        free(test_float);
        free(test_word);
        
        error /= count;
        printf("loss: %.10f", error);
    }

    system("cls");
    for (int i = 0; i < count; i++) free(words[i]);

    neural_net encoder;
    neural_net decoder;
    neural_net_init(&encoder, 3, (unsigned int[]) { 32, 128, 16 });
    neural_net_init(&decoder, 3, (unsigned int[]) { 16, 128, 32 });
    split_autoencoder(&word_autoencoder, &encoder, &decoder);

    

    neural_net next_word;
    neural_net_init(&next_word, 4, (unsigned int[]) { 32, 64, 64, 16 });

    
}