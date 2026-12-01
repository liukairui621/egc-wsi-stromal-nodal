suppressPackageStartupMessages({library(Matrix); library(data.table); library(SeuratObject)})
base <- "."
root <- file.path(base,"EGC_WSI_Stiff_LNM_2026")
out <- file.path(root,"metadata/gate3_5")
hub <- file.path(base,"00_DataHub_GC/scRNA_DecontX_QC")
ledger <- fread(file.path(hub,"_qc_metadata/ALL148_PATIENT_SAMPLE_CAPTURE_SOURCE_REUSE_RELATIONSHIPS.canonical.v2.tsv"))
atlas <- file.path(base,"GC_P1_PeritonealMet_CAF_Lipid_Spatial/data/gate2/scRNA/GSE183904/GSE183904_complete_annotated_atlas.rds")
pilot <- file.path(base,"PUBLIC_GI_CANCER_SCOUT_20260928/GC/metadata/processed_pilot/GSE206785")
gtf <- file.path(base,"GC_P1_PeritonealMet_CAF_Lipid_Spatial/metadata/gate2/scRNA/gencode.v44.basic.annotation.gtf.gz")
genes <- c("FAP","PLOD2","COL11A1","MMP11","COL12A1","LOXL2","INHBA","THBS2","PDPN","PROX1",
           "MYH11","DES","CNN1","ACTA2","DCN","LUM","EPCAM","KRT8","KRT18","KRT19",
           "SMTN","MYLK","LMOD1","MYOCD","ACTG2","RGS5","CSPG4","PDGFRB","MCAM","NOTCH3",
           "CTHRC1","RERGL","VSTM2A","ADAM28")
smc_class <- c("SMTN","MYLK","LMOD1","MYOCD","ACTG2")
peri_class <- c("RGS5","CSPG4","PDGFRB","MCAM","NOTCH3")
g <- fread(cmd=paste("gzip -dc",shQuote(gtf),"| awk -F '\t' '$3==\"gene\"'"), header=FALSE,quote="")
fid <- sub("\\..*$","",sub('.*gene_id "([^"]+)".*','\\1',g$V9))
symbol <- sub('.*gene_name "([^"]+)".*','\\1',g$V9)
map <- setNames(symbol[!duplicated(fid)],fid[!duplicated(fid)])
m1 <- as.data.table(readRDS(atlas)[[]], keep.rownames="atlas_cell")
m1[,key:=paste(gsm,source_barcode,sep="::")]
stopifnot(!anyDuplicated(m1$key))
m2 <- fread(cmd=paste("gzip -dc",shQuote(file.path(pilot,"GSE206785_metadata.txt.gz"))))
keys <- fread(cmd=paste("gzip -dc",shQuote(file.path(pilot,"GSE206785_scgex.txt.gz")),"| cut -d, -f1"), showProgress=FALSE)
stopifnot(nrow(keys)==nrow(m2), !anyDuplicated(keys$Cell),
          all(sub(".*-","",keys$Cell)==m2$Sample),
          all(paste0("P",sub("[NT]$","",m2$Sample))==m2$Patient))
m2[,key:=keys$Cell]
fwrite(m1[, .N, by=.(site,tumor_source,major_lineage,epithelial_status)], file.path(out,"gse183904_atlas_labels.tsv"),sep="\t")
fwrite(m2[, .N, by=.(Tissue,Type,Subtype,Annotation)],file.path(out,"gse206785_author_labels.tsv"),sep="\t")
out_rows <- list()
attest <- list()
for (i in which(ledger$source %in% c("GSE183904","GSE206785"))) {
  s <- ledger[i]
  is_primary <- s$tissue %in% c("Tumor","Primary")
  if (!is_primary) next
  f <- file.path(hub,paste(s$source,s$capture,sep="__"),"DecontX.corrected_counts.v1.rds")
  if (!file.exists(f)) {
    attest[[length(attest)+1L]] <- data.table(s[,.(source,capture,GSM,patient,tissue)], status="CACHE_MISSING")
    next
  }
  mat <- readRDS(f)
  nm <- unname(map[sub("\\..*$","",rownames(mat))])
  nm[rownames(mat) %in% genes] <- rownames(mat)[rownames(mat) %in% genes]
  targets <- lapply(genes, function(k) which(!is.na(nm) & nm==k))
  lib <- Matrix::colSums(mat)
  values <- t(vapply(targets,function(ii) if(length(ii)) Matrix::colSums(mat[ii,,drop=FALSE]) else rep(NA_real_,ncol(mat)),numeric(ncol(mat))))
  rownames(values) <- genes
  positive <- lib>0
  label <- rep(NA_character_,ncol(mat))
  if (s$source=="GSE183904") {
    ii <- match(paste(s$GSM,sub('^[^@]+@','',colnames(mat)),sep='::'),m1$key)
    aa <- m1[ii]
    valid <- !is.na(ii) & aa$patient_id==s$patient & aa$site=="Primary" & aa$tumor_source
    label[which(valid & aa$CAF_source_flag & aa$major_lineage=="Fibroblast")] <- "CAF"
    epi <- which(valid & aa$major_lineage=="Epithelial")
    label[epi] <- "Tumor_source_epithelium"
    # Only call malignancy when the cached label explicitly carries independent CNV support.
    label[epi[grepl("(^|_)cnv_(high|positive|malignant)($|_)",aa$epithelial_status[epi],ignore.case=TRUE)]] <- "Malignant_epithelium"
    mural <- which(valid & aa$major_lineage=="Pericyte")
    x <- log1p(sweep(values[c(smc_class,peri_class),mural,drop=FALSE],2,pmax(lib[mural],1),"/")*10000)
    pred <- colSums(x[smc_class,,drop=FALSE]>0,na.rm=TRUE)>=2 &
      colMeans(x[smc_class,,drop=FALSE],na.rm=TRUE)>colMeans(x[peri_class,,drop=FALSE],na.rm=TRUE)
    label[mural[which(pred)]] <- "SMC_marker_proxy"
  } else {
    ii <- match(colnames(mat),m2$key)
    aa <- m2[ii]
    valid <- !is.na(ii) & aa$Sample==s$capture & aa$Patient==s$patient & aa$Tissue=="Tumor"
    label[which(valid & aa$Type=="Fibroblast" & grepl("_Activated_",aa$Annotation,fixed=TRUE))] <- "CAF"
    label[which(valid & aa$Type=="Mural" & aa$Subtype=="L07")] <- "SMC"
    label[which(valid & aa$Type=="Epithelial" & aa$Subtype!="EP12")] <- "Tumor_source_epithelium"
  }
  status <- if (sum(valid,na.rm=TRUE)>0) "KEYED_MATCH" else "LABEL_LINK_MISSING"
  attest[[length(attest)+1L]] <- data.table(s[,.(source,capture,GSM,patient,tissue)],status,
   matrix_n=ncol(mat),key_match=sum(!is.na(ii)),qualified_match=sum(valid,na.rm=TRUE),
   caf_n=sum(label=="CAF"&positive,na.rm=TRUE),smc_n=sum(label %in% c("SMC","SMC_marker_proxy")&positive),
   source_epi_n=sum(label=="Tumor_source_epithelium"&positive,na.rm=TRUE),
   malignant_epi_n=sum(label=="Malignant_epithelium"&positive,na.rm=TRUE))
  for (role in unique(na.omit(label))) {
    select <- which(label==role & positive)
    if (!length(select)) next
    out_rows[[length(out_rows)+1L]] <- data.table(source=s$source,capture=s$capture,GSM=s$GSM,
      donor_id=s$patient,compartment=role,cells=length(select),corrected_library=sum(lib[select]),
      gene=genes,corrected_count=rowSums(values[,select,drop=FALSE]))
  }
}
fwrite(rbindlist(out_rows,fill=TRUE),file.path(out,"scrna_capture_pseudobulks.tsv"),sep="\t",na="NA")
fwrite(rbindlist(attest,fill=TRUE),file.path(out,"scrna_capture_keys.tsv"),sep="\t",na="NA")
