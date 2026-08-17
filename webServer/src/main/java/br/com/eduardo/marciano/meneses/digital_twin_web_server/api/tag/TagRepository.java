package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;

public interface TagRepository extends JpaRepository<@NonNull Tag, @NonNull Long> {
}
