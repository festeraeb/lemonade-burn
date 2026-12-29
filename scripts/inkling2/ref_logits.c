// ref_logits <model.gguf> <mode> <ids.txt> <out> [n_greedy]
// Copy of scripts/qwen/ref_logits.c for the Inkling reference run, with these changes:
//   * usage message when args are missing
//   * n_ctx 4096 / n_batch 2048 (the 1200-token SWA prompt does not fit the old 1024 batch)
//   * greedy generates n_greedy ids (argv[5] or env REF_GREEDY, default 64; the original hardcoded 48)
//   * flash attention disabled by default (matches `eval-callback -fa off`); REF_FA=auto|on overrides
//   * tok mode: if <ids.txt> is not an existing file it is tokenised as a literal string and printed to stdout
//   * logits/logits1/greedy refuse prompts longer than 2048 ids instead of overflowing the batch
//   * tok, tokf and detok load the vocabulary only; env REF_NO_REPACK=1 loads the weights without the CPU repack
//     (a 95B expert model otherwise spends about 20 minutes repacking at every start)
//  mode "logits":  ids.txt has one prompt per line (space-separated token ids, no BOS). For every position writes the
//                  full f32 logits (n_vocab floats) to <out>; positions of all prompts concatenated; one decode per prompt.
//  mode "logits1": same, but fed one token per decode call (token-by-token).
//  mode "greedy":  per prompt writes "<prompt ids> | <n_greedy greedy ids>" (one line) to <out>.
//  mode "tokf":    <ids.txt> is a text FILE tokenised verbatim as ONE text (no escape processing); ids written as one line to <out>.
//  mode "tok":     text lines (the two characters \n = newline) -> ids lines. mode "detok": ids lines -> text.
// Uses llama.cpp (MIT) as the reference implementation.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"
#define MAXN 2048
static int readline_ids(FILE*f,int**ids){char*line=NULL;size_t cap=0;ssize_t n=getline(&line,&cap,f);if(n<=0)return -1;int c=0,m=1024;int*a=malloc(m*4);char*p=line,*e;while(1){long v=strtol(p,&e,10);if(e==p)break;if(c==m){m*=2;a=realloc(a,m*4);}a[c++]=v;p=e;}free(line);*ids=a;return c;}
static int tok_line(const struct llama_vocab*vocab,const char*line,ssize_t k,FILE*out){
  char*t=malloc(k+1);int m=0;for(int i=0;i<k;i++){if(line[i]=='\\'&&line[i+1]=='n'){t[m++]='\n';i++;}else t[m++]=line[i];}
  int cap=m+16; int*ids=malloc(4*cap);int c=llama_tokenize(vocab,t,m,ids,cap,false,true);
  if(c<0){cap=-c;ids=realloc(ids,4*cap);c=llama_tokenize(vocab,t,m,ids,cap,false,true);}
  for(int i=0;i<c;i++)fprintf(out,i?" %d":"%d",ids[i]);fprintf(out,"\n");free(t);free(ids);return c;}
int main(int argc,char**argv){
  if(argc<5&&!(argc==4&&!strcmp(argv[2],"tok"))){fprintf(stderr,"usage: %s <model.gguf> <logits|logits1|greedy|tok|tokf|detok> <ids.txt|text.txt> <out> [n_greedy]\n       %s <model.gguf> tok \"literal text\"   (prints ids to stdout)\n",argv[0],argv[0]);return 1;}
  llama_backend_init();
  struct llama_model_params mp=llama_model_default_params(); mp.n_gpu_layers=0;
  // text modes need the vocabulary only; REF_NO_REPACK=1 keeps the weights as they are in the file (mapped, not repacked at load)
  int text_mode=!strcmp(argv[2],"tok")||!strcmp(argv[2],"tokf")||!strcmp(argv[2],"detok");
  if(text_mode)mp.vocab_only=true;
  if(getenv("REF_NO_REPACK")&&!strcmp(getenv("REF_NO_REPACK"),"1"))mp.use_extra_bufts=false;
  struct llama_model*model=llama_model_load_from_file(argv[1],mp); if(!model){fprintf(stderr,"load failed\n");return 1;}
  const struct llama_vocab*vocab=llama_model_get_vocab(model); int nv=llama_vocab_n_tokens(vocab);
  if(!strcmp(argv[2],"tok")&&argc==4){FILE*t=fopen(argv[3],"r");if(t){fclose(t);}else{tok_line(vocab,argv[3],strlen(argv[3]),stdout);return 0;}}
  struct llama_context_params cp=llama_context_default_params(); cp.n_ctx=4096; cp.n_batch=MAXN; cp.n_ubatch=512; cp.n_threads=atoi(getenv("NT")?getenv("NT"):"16"); cp.n_threads_batch=cp.n_threads;
  { const char*fa=getenv("REF_FA"); cp.flash_attn_type = !fa||!strcmp(fa,"off") ? LLAMA_FLASH_ATTN_TYPE_DISABLED : !strcmp(fa,"on") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO; }
  struct llama_context*ctx=text_mode?NULL:llama_init_from_model(model,cp); if(!ctx&&!text_mode){fprintf(stderr,"ctx failed\n");return 1;}
  if(!strcmp(argv[2],"tokf")){FILE*in=fopen(argv[3],"rb");if(!in){fprintf(stderr,"cannot open %s\n",argv[3]);return 1;}fseek(in,0,SEEK_END);long sz=ftell(in);fseek(in,0,SEEK_SET);char*t=malloc(sz+1);if(fread(t,1,sz,in)!=(size_t)sz){return 1;}fclose(in);
    int cap=sz+16;int*ids=malloc(4*cap);int c=llama_tokenize(vocab,t,sz,ids,cap,false,true);if(c<0){cap=-c;ids=realloc(ids,4*cap);c=llama_tokenize(vocab,t,sz,ids,cap,false,true);}
    FILE*out=fopen(argv[4],"w");for(int i=0;i<c;i++)fprintf(out,i?" %d":"%d",ids[i]);fprintf(out,"\n");fclose(out);return 0;}
  if(!strcmp(argv[2],"tok")||!strcmp(argv[2],"detok")){
    FILE*in=fopen(argv[3],"r"),*out=fopen(argv[4],"w"); char*line=NULL;size_t cap=0;ssize_t k;
    while((k=getline(&line,&cap,in))>0){ if(line[k-1]=='\n')line[--k]=0;
      if(argv[2][0]=='t') tok_line(vocab,line,k,out);
      else{ char*p=line;char*e;while(1){long v=strtol(p,&e,10);if(e==p)break;char buf[256];int w=llama_token_to_piece(vocab,v,buf,255,0,true);for(int i=0;i<w;i++){if(buf[i]=='\n')fputs("\\n",out);else fputc(buf[i],out);}p=e;}fprintf(out,"\n");}
    } fclose(out); return 0;}
  int greedy=!strcmp(argv[2],"greedy"); int one=!strcmp(argv[2],"logits1");
  int ng=argc>5?atoi(argv[5]):(getenv("REF_GREEDY")?atoi(getenv("REF_GREEDY")):64);
  FILE*in=fopen(argv[3],"r"); FILE*out=fopen(argv[4],"wb");
  int*ids; int n; struct llama_batch b=llama_batch_init(MAXN,0,1);
  while((n=readline_ids(in,&ids))>0){
    if(n>MAXN){fprintf(stderr,"prompt of %d ids exceeds %d\n",n,MAXN);return 2;}
    llama_memory_clear(llama_get_memory(ctx),true);
    if(one){for(int i=0;i<n;i++){b.n_tokens=1;b.token[0]=ids[i];b.pos[0]=i;b.n_seq_id[0]=1;b.seq_id[0][0]=0;b.logits[0]=1;if(llama_decode(ctx,b)){fprintf(stderr,"decode failed\n");return 2;}fwrite(llama_get_logits_ith(ctx,0),4,nv,out);}free(ids);continue;}
    b.n_tokens=n; for(int i=0;i<n;i++){b.token[i]=ids[i];b.pos[i]=i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=greedy?(i==n-1):1;}
    if(llama_decode(ctx,b)){fprintf(stderr,"decode failed\n");return 2;}
    if(!greedy){for(int i=0;i<n;i++)fwrite(llama_get_logits_ith(ctx,i),4,nv,out);}
    else{
      for(int i=0;i<n;i++)fprintf(out,"%d ",ids[i]); fprintf(out,"|");
      int pos=n; float*lg=llama_get_logits_ith(ctx,n-1);
      for(int s=0;s<ng;s++){int best=0;for(int v=1;v<nv;v++)if(lg[v]>lg[best])best=v; fprintf(out," %d",best);
        b.n_tokens=1;b.token[0]=best;b.pos[0]=pos++;b.n_seq_id[0]=1;b.seq_id[0][0]=0;b.logits[0]=1;
        if(llama_decode(ctx,b)){fprintf(stderr,"decode failed\n");return 2;} lg=llama_get_logits_ith(ctx,0);}
      fprintf(out,"\n");
    }
    free(ids);
  }
  fclose(out); return 0;}
