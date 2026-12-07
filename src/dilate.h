
#ifndef DILATE_H
#define DILATE_H

#define UNMAPPED 255

typedef enum {CUBE, SPHERE} kernel_shape;
typedef struct Kernel_ {
    uint8_t      size;
    kernel_shape shape;
} Kernel;

typedef struct Labels_ {
    size_t  n;
    uint8_t *labels;
} Labels;

uint8_t in_labels(uint8_t tag, Labels labels) {
    size_t i;
    for (i=0; i<labels.n; i++)
        if (labels.labels[i] == tag)
            return 1;
    return 0;
}

unsigned long dilate(uint8_t *src, uint8_t *out, npy_intp *dim, npy_intp *stride,
                     uint8_t from, Labels into, uint8_t newlabel, Kernel kernel) {

    int rsquared = kernel.size * kernel.size;
    unsigned long matches = 0;

    #pragma omp parallel for reduction(+:matches) schedule(dynamic)
    for (unsigned int i=0; i<dim[0]; i++) {
      for (unsigned int j=0; j<dim[1]; j++) {
        for (unsigned int k=0; k<dim[2]; k++) {
        
            // Is the kernel centred on a valve voxel?
            uint8_t tag;
            tag = src[  i * stride[0]
                      + j * stride[1]
                      + k * stride[2] ];
            // If not, move on
            if (tag != from) continue;
    
            // Some kernel processing variables. Declared inside loop to ensure
            // private to thread
            int di, dj, dk;
            int ip, jp, kp;
            int index;

            for (di=-kernel.size; di<=kernel.size; di++) {
              ip = i + di;
              if ((ip < 0) || (ip >= dim[0])) continue;

              for (dj=-kernel.size; dj<=kernel.size; dj++) { 
                jp = j + dj;
                if ((jp < 0) || (jp >= dim[1])) continue;

                for (dk=-kernel.size; dk<=kernel.size; dk++) {
                  kp = k + dk;
                  if ((kp < 0) || (kp >= dim[2])) continue;

                  index = ip * stride[0]
                        + jp * stride[1]
                        + kp * stride[2];

                  // Only remap voxels of tag source value
                  tag = src[index];
                  if (!in_labels(tag, into))
                      continue;

                  if (kernel.shape == CUBE) {
                      out[index] = newlabel;
                      matches++;
                  } else if (kernel.shape == SPHERE) {
                    if ((di*di + dj*dj + dk*dk) <= rsquared) {
                      out[index] = newlabel;
                      matches++;
                    }
                  }

                }
              }
            }

        }
      }
    }
    return matches;
}

#endif // DILATE_H
