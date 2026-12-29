#ifndef FLOWFIELD_SOLID_H
#define FLOWFIELD_SOLID_H

/* What is solid, from a surface, outlines or a drawing. */
namespace flowfield {

void voxels(const double* triangles, long count, const int n[3], unsigned char* inside);
void fill(const double* points, long count, const int* starts, long outlines, int width, int height, bool parity, unsigned char* inside);
void shut(const unsigned char* marks, int width, int height, unsigned char* inside);

} // namespace flowfield
#endif // FLOWFIELD_SOLID_H
