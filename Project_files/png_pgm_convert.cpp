/* Va messo PRIMA di qualunque #include: disattiva gli errori C4996 di
   Visual Studio su fopen/fscanf/sprintf ("unsafe", vuole le varianti _s).
   Serve sia per il codice qui sotto sia per stb_image_write.h, che usa
   sprintf() internamente. */
#define _CRT_SECURE_NO_WARNINGS

/* ============================================================
 * png_pgm_convert.cpp
 *
 * Piccolo tool a riga di comando per convertire PNG <-> PGM (P5, 8 bit,
 * scala di grigi), da compilare come progetto C++ separato in Visual
 * Studio -- niente Python, niente altre dipendenze a runtime.
 *
 * Usa tre header-only library pubblico dominio (nothings/stb):
 *   stb_image.h          -> decodifica PNG (e altri formati) in memoria
 *   stb_image_write.h    -> codifica PNG da un buffer in memoria
 *   stb_image_resize2.h  -> ridimensionamento (solo per to_pgm, opzionale)
 * Vanno scaricati una volta sola da:
 *   https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
 *   https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
 *   https://raw.githubusercontent.com/nothings/stb/master/stb_image_resize2.h
 * e messi nella stessa cartella di questo file.
 *
 * La lettura/scrittura del PGM invece non usa nessuna libreria: e'
 * lo stesso identico formato (e quasi lo stesso codice) di
 * readPGM()/writePGM() in image_filter.cu.
 *
 * Build (riga di comando, es. "Developer Command Prompt for VS"):
 *   cl /O2 png_pgm_convert.cpp /Fe:png_pgm_convert.exe
 * (oppure: crealo come progetto Console App in Visual Studio e aggiungi
 * questo file + i tre header nella stessa cartella)
 *
 * Uso:
 *   png_pgm_convert.exe to_pgm input.png output.pgm [larghezza altezza]
 *   png_pgm_convert.exe to_png input.pgm output.png
 * ============================================================ */

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

/* ---- stesso formato di writePGM() in image_filter.cu ---- */
static void write_pgm(const char* filename, unsigned char* data, int width, int height) {
    FILE* f = fopen(filename, "wb");
    if (!f) { fprintf(stderr, "Impossibile scrivere %s\n", filename); exit(1); }
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(data, 1, (size_t)width * height, f);
    fclose(f);
}

/* ---- stesso formato di readPGM() in image_filter.cu ---- */
static unsigned char* read_pgm(const char* filename, int* width, int* height) {
    FILE* f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Impossibile aprire %s\n", filename); exit(1); }

    char magic[3] = { 0 };
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) {
        fprintf(stderr, "Formato non supportato (serve PGM binario P5)\n");
        exit(1);
    }

    int c = fgetc(f);
    while (c == '#') { while (fgetc(f) != '\n'); c = fgetc(f); } /* salta commenti */
    ungetc(c, f);

    int maxval;
    if (fscanf(f, "%d %d %d", width, height, &maxval) != 3) {
        fprintf(stderr, "Header PGM non valido\n");
        exit(1);
    }
    fgetc(f); /* singolo whitespace dopo maxval */

    int npixel = (*width) * (*height);
    unsigned char* data = (unsigned char*)malloc((size_t)npixel);
    if (fread(data, 1, (size_t)npixel, f) != (size_t)npixel) {
        fprintf(stderr, "Dati PGM troncati in %s\n", filename);
        exit(1);
    }
    fclose(f);
    return data;
}

/* target_w/target_h a 0 = nessun ridimensionamento, mantiene la risoluzione
   originale della PNG (il caso normale: image_filter.cu legge width/height
   dall'header del PGM e si adatta da solo a qualunque dimensione). */
static void to_pgm(const char* png_path, const char* pgm_path, int target_w, int target_h) {
    int width, height, channels_in_file;
    /* l'ultimo parametro (1) forza la conversione in scala di grigi,
       qualunque sia il formato originale della PNG (RGB, RGBA, ecc.) */
    unsigned char* loaded = stbi_load(png_path, &width, &height, &channels_in_file, 1);
    if (!loaded) {
        fprintf(stderr, "Impossibile leggere %s: %s\n", png_path, stbi_failure_reason());
        exit(1);
    }

    unsigned char* out_data = loaded;
    int out_w = width, out_h = height;

    if (target_w > 0 && target_h > 0) {
        out_data = (unsigned char*)malloc((size_t)target_w * target_h);
        stbir_resize_uint8_linear(loaded, width, height, 0,
                                   out_data, target_w, target_h, 0,
                                   STBIR_1CHANNEL);
        out_w = target_w;
        out_h = target_h;
    }

    write_pgm(pgm_path, out_data, out_w, out_h);
    printf("%s -> %s  (%dx%d)\n", png_path, pgm_path, out_w, out_h);

    if (out_data != loaded) free(out_data);
    stbi_image_free(loaded);
}

static void to_png(const char* pgm_path, const char* png_path) {
    int width, height;
    unsigned char* data = read_pgm(pgm_path, &width, &height);
    if (!stbi_write_png(png_path, width, height, 1, data, width)) {
        fprintf(stderr, "Impossibile scrivere %s\n", png_path);
        exit(1);
    }
    printf("%s -> %s  (%dx%d)\n", pgm_path, png_path, width, height);
    free(data);
}

int main(int argc, char** argv) {
    bool is_to_pgm = argc >= 2 && strcmp(argv[1], "to_pgm") == 0;
    bool is_to_png = argc >= 2 && strcmp(argv[1], "to_png") == 0;
    bool args_ok = (is_to_pgm && (argc == 4 || argc == 6)) || (is_to_png && argc == 4);

    if (!args_ok) {
        printf("Uso:\n");
        printf("  %s to_pgm input.png output.pgm [larghezza altezza]\n", argv[0]);
        printf("  %s to_png input.pgm output.png\n", argv[0]);
        return 1;
    }

    if (is_to_pgm) {
        int target_w = 0, target_h = 0;
        if (argc == 6) {
            target_w = atoi(argv[4]);
            target_h = atoi(argv[5]);
        }
        to_pgm(argv[2], argv[3], target_w, target_h);
    } else {
        to_png(argv[2], argv[3]);
    }
    return 0;
}
