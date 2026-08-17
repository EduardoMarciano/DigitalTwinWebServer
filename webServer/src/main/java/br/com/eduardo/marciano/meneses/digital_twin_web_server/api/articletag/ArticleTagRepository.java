package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.articletag;

import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;

public interface ArticleTagRepository
		extends JpaRepository<@NonNull ArticleTag, @NonNull ArticleTagId> {
}
